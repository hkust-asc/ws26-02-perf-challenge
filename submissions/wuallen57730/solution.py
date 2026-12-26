"""
LegacyFlow:自訂 CUDA kernel(kernels.cu、attn_tc.cu -> libkernels.so,ctypes 載入)。輸入輸出都是 FP64;
低精度只用在有誤差上界的地方:
  stencil 的反應項 -0.1 tanh(c) + 0.05 sin(c) 用 FP32(kernels.cu 1 節,附誤差分析);
  大 N 的 attention 用 FP16 Tensor Core 粗算,權重大的 key 用 FP64,每列算誤差上界,超過預算
  (energy_budget)的列用 FP64 重算(attn_tc.cu 開頭有完整說明)。

三個階段,只把工作排進 torch 的 stream:
  attention:_attention_fp64(P, T, sqrt_d) 或 TcAttention        T = P M
  scatter_add(grid_dev, coords_dev, energy_dev)                   (in-place)
  stencil(grid_dev, other_dev, steps, dt) -> 結果所在的 buffer
solve() 負責 H2D / D2H,以及大格子時把 H2D、stencil、D2H 切成 row band 重疊(_solve_banded)。
"""
import ctypes
import math
import os
import sys
import time

import numpy as np
import torch

_DEV = torch.device("cuda")
_HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_HERE, "libkernels.so"))
_vp, _i, _d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
_lib.lf_last_error.restype = _i
_lib.lf_tb_stencil.argtypes = [_vp, _vp, _i, _i, _i, _d, _i, _i, _vp]
_lib.lf_tb_stencil.restype = _i
_lib.lf_stencil.argtypes = [_vp, _vp, _i, _i, _i, _d, _vp]
_lib.lf_stencil.restype = _i
_lib.lf_tb_band.argtypes = [_vp, _vp, _vp, _vp, _vp, _i, _i, _i, _i, _i, _i, _d, _i, _i, _i, _i, _vp]
_lib.lf_mix_ok.argtypes = [_i, _d]
_lib.lf_mix_ok.restype = _i
_lib.lf_scatter.argtypes = [_vp, _vp, _vp, _i, _i, _vp]
_lib.lf_scatter_rows.argtypes = [_vp, _vp, _vp, _i, _i, _i, _i, _vp]
_lib.lf_softmax_rows.argtypes = [_vp, _vp, _i, _i, _d, _d, _vp]
_lib.lf_energy.argtypes = [_vp, _vp, _vp, _i, _i, _vp]
_lib.lf_attn_fused16.argtypes = [_vp, _vp, _vp, _vp, _i, _d, _d, _vp]
_lib.lf_attn_flash32.argtypes = [_vp, _vp, _vp, _i, _i, _d, _d, _vp]
_lib.lf_attn_flash32.restype = _i
_lib.lf_tc_prep.argtypes = [_vp, _vp, _d] + [_i] * 4 + [_vp] * 11
_lib.lf_tc_segments.argtypes = [_i, _i, _i]
_lib.lf_tc_segments.restype = _i
_lib.lf_tc_max.argtypes = [_vp] * 6 + [_i] * 4 + [_d] + [_vp] * 6
_lib.lf_tc_run.argtypes = [_vp] * 12 + [_i] * 3 + [_d] + [_i] * 2 + [_vp] * 10
_lib.lf_tc_final.argtypes = [_vp, _vp, _i, _vp, _vp, _vp, _i, _d] + [_vp] * 4 + [_i] * 3 + [_vp] * 4


def _stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


# ---------------------------------------------------------------------------
# Stage 1: attention energy
#   S[i, j] = (T_i . P_j) / sqrt(D),  T = P M;  energy_i = || softmax(S_i) P ||^2
# 1/sqrt(D) 不先乘進 T:每個 kernel 拿到原始內積 T_i . P_j,再對每個元素算正確捨入的 / sqrt(D)
# (kernels.cu 的 div_sqrtd,和 IEEE 除法逐位元相同),和 legacy_sim 的 acc / sqrt(D) 一樣。內積是精確值時(例如整數輸入),分數和參考逐位元相同,
# 完全相等的分數(ties)也保持相等。若先算 (P M) / sqrt(D),T 的捨入會把 tie 拆開。
# 依 D 選路徑(V100 上實測的分界):
#   D <= 16      : fused kernel,一列一個 thread group,不寫出 N x N(需要 shift 上界,見下)
#   16 < D <= 32 : flash kernel,online softmax(精確的 running max),不寫出 N x N
#   D > 32       : cuBLAS DGEMM 寫出一段列的 S,自訂 softmax kernel,再一次 DGEMM
#   D > 32 且 N 大:先試 TcAttention(見 _use_tc),上面的 cuBLAS 路徑負責沒通過誤差上界的列
# ---------------------------------------------------------------------------
_S_CHUNK_BYTES = 1 << 30      # cuBLAS 路徑一段列的 S 最多佔多少 bytes
_MAX_GAP = 600.0              # fused 路徑的平移量 m_i 和真正列最大值的差距上限


def _attention_cublas(P, T, energy, sqrt_d):
    """T 可以只是一部分列(n 列);energy 的長度是 n。"""
    N, D = P.shape
    n = T.shape[0]
    st = _stream()
    rows = max(1, min(n, _S_CHUNK_BYTES // (8 * N)))
    S = torch.empty((rows, N), dtype=torch.float64, device=P.device)
    lsum = torch.empty(rows, dtype=torch.float64, device=P.device)
    U = torch.empty((rows, D), dtype=torch.float64, device=P.device)
    for i in range(0, n, rows):
        r = min(rows, n - i)
        Sv = S[:r]
        torch.mm(T[i:i + r], P.T, out=Sv)                     # 原始內積
        _lib.lf_softmax_rows(Sv.data_ptr(), lsum.data_ptr(), r, N, sqrt_d, 1.0 / sqrt_d, st)   # S <- exp(S/√D - max)
        Uv = U[:r]
        torch.mm(Sv, P, out=Uv)                               # 未正規化的 E P
        _lib.lf_energy(Uv.data_ptr(), lsum.data_ptr(), energy[i:i + r].data_ptr(), r, D, st)


def _attention_fused16(P, T, energy, sqrt_d):
    """回傳 False 表示平移量差距太大,要改走 cuBLAS 路徑。"""
    N, D = P.shape
    # Cauchy-Schwarz:s_ij <= |T_i| max_j |P_j| / √D;對角線 s_ii 是列最大值的下界
    m = torch.linalg.vector_norm(T, dim=1) * torch.linalg.vector_norm(P, dim=1).max() / sqrt_d
    gap = (m - (T * P).sum(dim=1) / sqrt_d).max().item()
    if not (gap <= _MAX_GAP):
        return False
    if D != 16:                                               # 補 0 到 16 欄(精確)
        Tp = torch.zeros((N, 16), dtype=torch.float64, device=P.device)
        Kp = torch.zeros((N, 16), dtype=torch.float64, device=P.device)
        Tp[:, :D] = T
        Kp[:, :D] = P
    else:
        Tp, Kp = T.contiguous(), P.contiguous()
    _lib.lf_attn_fused16(Tp.data_ptr(), Kp.data_ptr(), m.data_ptr(), energy.data_ptr(), N, sqrt_d,
                         1.0 / sqrt_d, _stream())
    return True


# ---------------------------------------------------------------------------
# D > 32、N 夠大:Tensor Core 路徑(attn_tc.cu)
# ---------------------------------------------------------------------------
_TC_FRAC = 28.0               # 預期頭部比例 > _TC_FRAC / DP 時,FP64 路徑比較快(只影響速度)


_TC_RMIN = 5e-8               # 容許的相對誤差比這更小時,頭部太大,直接走 FP64


def _use_tc(N, D):
    """整個 solve() 實測的分界;D 越小,分數分布越窄,頭部比例越高。只影響速度。"""
    nmin = 4096 if D > 64 else 7168 if D >= 56 else 12288
    return 32 < D <= 128 and nmin <= N <= 65536


class TcAttention:
    """1. __init__:把 T/√D、P 拆成 FP16 片段,粗算每列的 ln Σ exp(s) 和頭/尾門檻(排進 GPU,不等)。
    2. run():粗算分數、尾部加權和(Tensor Core)、頭部(FP64)。
    3. finish(rmax):energy 和每列的誤差上界 rb,數出 rb <= rmax 不成立的列(含 NaN)。
    4. repair():那些列用 FP64 路徑重算。
    rmax 由 energy_budget 給;誤差上界的推導見 attn_tc.cu 的 gate_bound。"""

    def __init__(self, P, T, sqrt_d, rt):
        """rt:rmax 的估計。門檻瞄準比 rt 小 1.6 到 1.7 倍,讓幾乎每一列都通過。"""
        N, D = P.shape
        self.N, self.DP, self.NP = N, max(64, -(-D // 32) * 32), -(-N // 256) * 256
        DP, NP, dev = self.DP, self.NP, P.device
        self.sqrt_d = sqrt_d
        self.X = torch.empty((4, NP, DP), dtype=torch.float16, device=dev)     # T1, T2, P1, P2
        self.row = torch.empty((6, NP), dtype=torch.float32, device=dev)       # tu, pu, gk, cref, thr, ke
        self.stat = torch.empty(2 * NP * 7 + 8, dtype=torch.float64, device=dev)       # stT, stP, pst
        self.x = [x.data_ptr() for x in self.X]
        self.r = r = [x.data_ptr() for x in self.row]
        self.stT, self.pst = self.stat.data_ptr(), self.stat[2 * NP * 7:].data_ptr()
        _lib.lf_tc_prep(T.data_ptr(), P.data_ptr(), 1.0 / sqrt_d, N, NP, D, DP, *self.x, *r[:3], self.stT,
                        self.stat[NP * 7:].data_ptr(), self.pst, _stream())
        if D != DP:
            T, P = (torch.nn.functional.pad(x, (0, DP - D)) for x in (T, P))
        self.T, self.P = T, P
        ns = _lib.lf_tc_segments(NP // 256, -(-N // 64), 5)
        rtarget = rt / (1.4 + 0.0026 * DP)
        cseg = torch.empty(2 * ns * NP, dtype=torch.float32, device=dev)
        self.frac = torch.empty(1, dtype=torch.float32, device=dev)
        _lib.lf_tc_max(self.x[0], self.x[2], r[0], r[1], self.stT, self.pst, N, NP, DP, ns, rtarget,
                       cseg.data_ptr(), *r[3:], self.frac.data_ptr(), _stream())

    def worth_it(self):
        """預期頭部夠小(host 在這裡等粗算做完)。NaN 也回傳 False。"""
        return self.frac.item() <= _TC_FRAC / self.DP

    def run(self):
        N, NP, DP, dev, r = self.N, self.NP, self.DP, self.P.device, self.r
        KT = -(-N // 64)
        self.nst, self.nsh = nst, nsh = _lib.lf_tc_segments(KT, KT, 5), min(KT, 5)
        f64 = lambda *n: torch.empty(n, dtype=torch.float64, device=dev)
        self.mask = torch.empty(KT * KT * 64, dtype=torch.int64, device=dev)
        self.Ut = torch.empty((nst, NP, DP), dtype=torch.float32, device=dev)
        self.Uh, self.lh, self.lt, self.gt = f64(nsh, NP, DP), f64(nsh, NP), f64(NP), f64(NP)
        self.idx = torch.empty(2 * N + 257, dtype=torch.int32, device=dev)     # nhead, perm, hist, nbad
        nh, perm, hist, self.pbad = (self.idx[i:].data_ptr() for i in (0, N, 2 * N, 2 * N + 256))
        self.energy, self.rb = f64(N), f64(N)
        _lib.lf_tc_run(self.T.data_ptr(), self.P.data_ptr(), *self.x, *r, N, NP, DP, 1.0 / self.sqrt_d, nst, nsh,
                       self.mask.data_ptr(), self.Ut.data_ptr(), self.lt.data_ptr(), self.gt.data_ptr(),
                       self.Uh.data_ptr(), self.lh.data_ptr(), nh, perm, hist, _stream())

    def finish(self, rmax):
        self.rmax = rmax
        _lib.lf_tc_final(self.Uh.data_ptr(), self.lh.data_ptr(), self.nsh, self.Ut.data_ptr(), self.lt.data_ptr(),
                         self.gt.data_ptr(), self.nst, rmax, self.r[4], self.r[5], self.stT, self.pst, self.N,
                         self.NP, self.DP, self.energy.data_ptr(), self.rb.data_ptr(), self.pbad, _stream())
        return self.energy

    def repair(self):
        """host 等 GPU 算完;有列沒通過就用 FP64 重算那些列。回傳重算的列數。"""
        self.nbad = self.idx[-1].item()
        if self.nbad:
            bad = torch.nonzero(~(self.rb <= self.rmax)).reshape(-1)
            e = torch.empty(self.nbad, dtype=torch.float64, device=self.P.device)
            _attention_cublas(self.P, self.T[bad], e, self.sqrt_d)
            self.energy[bad] = e
        return self.nbad


def energy_budget(gmax, steps, dt):
    """energy 每個元素容許的相對誤差 r,使 final_grid 和 energy 都在容許誤差 1e-6 + 1e-5 |ref| 內。

    設 c0 是沒有粒子時的格子,c* 是精確 energy 的格子,c 是相對誤差 <= r 的 energy 的格子。
    反應項 R(x) = -0.1 tanh x + 0.05 sin x 滿足 R(0) = 0、R' 在 [-0.15, 0.05]。由均值定理,兩個解的差
    每步乘上非負權重:四鄰各 0.2 dt,中心 1 - 0.8 dt + dt R'(xi),落在 [1 - 0.95 dt, 1 - 0.75 dt]
    (0 <= dt <= 1)。所以 n 步之後
      |c0| <= A Gmax,                 A = (1 + 0.05 dt)^n        (權重和 <= 1 + 0.05 dt)
      0 <= c* - c0 <= |c*| + A Gmax                               (注入的 energy >= 0)
      |c - c*| <= r K (c* - c0),      K = ((1 - 0.75 dt) / (1 - 0.95 dt))^n
    最後一式:c - c* 和 c* - c0 的鄰居權重相同、中心權重的比 <= (1 - 0.75 dt)/(1 - 0.95 dt),把 n 步
    展開成路徑和逐項比較。因此 |c - c*| <= r K |c*| + r K A Gmax:負背景把格子抵消到 0 時,只剩
    第二項要塞進 1e-6。stencil 的 FP32 反應項最多再用掉 b(kernels.cu 1 節)。取
      r K <= 0.9e-5,  r K A Gmax <= 0.9e-6 - b。"""
    if not (0.0 <= dt <= 1.0):
        return 0.0
    n = max(0, steps)
    if n * math.log((1 - 0.75 * dt) / (1 - 0.95 * dt)) > 600.0:      # K 會溢位;走 FP64
        return 0.0
    A = (1 + 0.05 * dt) ** n
    K = ((1 - 0.75 * dt) / (1 - 0.95 * dt)) ** n
    b = 2.0e-8 * (A - 1) / 0.05 if _mix(steps, dt) else 0.0
    return min(0.9e-5, max(0.0, 0.9e-6 - b) / max(A * gmax, 1e-300)) / K


def attention_energy(P, M):
    """energy[i] = || softmax(P M P^T / sqrt(D))[i] @ P ||^2,FP64。"""
    P = P.contiguous()
    return _attention_fp64(P, P @ M, math.sqrt(P.shape[1]))


def _attention_fp64(P, T, sqrt_d):
    """T = P M,不含 1/√D;sqrt_d 和 legacy_sim 一樣是 sqrt(float(D))。"""
    N, D = P.shape
    energy = torch.empty(N, dtype=torch.float64, device=P.device)
    if N == 0:
        return energy
    if D <= 16:
        if _attention_fused16(P, T, energy, sqrt_d):
            return energy
    elif D <= 32:
        if _lib.lf_attn_flash32(T.data_ptr(), P.data_ptr(), energy.data_ptr(), N, D, sqrt_d,
                                1.0 / sqrt_d, _stream()) == 0:
            return energy
    _attention_cublas(P, T, energy, sqrt_d)
    return energy


# ---------------------------------------------------------------------------
# Stage 2 / 3: scatter-add 和 stencil
# ---------------------------------------------------------------------------
def scatter_add(grid, coords, energy):
    N = coords.shape[0]
    if N == 0:
        return
    _lib.lf_scatter(grid.data_ptr(), coords.data_ptr(), energy.data_ptr(), N, grid.shape[1],
                    _stream())


# Temporal blocking:每個 kernel launch 推進 K 步(kernels.cu 1a),中間步只在 register /
# shared memory,DRAM 流量約變成 1/K。V100 在 150 W 上限下是功耗受限,K = 4 時 FP32 反應項
# 和全 FP64 都最快或接近最快(2048² 持續跑實測)。最後一段不足 K 步就用剩下的步數。
# _mix:kernels.cu 的誤差上界(依 steps、dt)<= 5e-7 才用 FP32 反應項,否則全程 FP64。
# 全 FP64 時小格子(< _TB_MIN_CELLS)一個 K 步 launch 的 block 太少,一步一個 launch(kernels.cu 1c)較快。
_K_MAX = 4
_TB_MIN_CELLS = 1 << 19


def _mix(steps, dt):
    return 1 if _lib.lf_mix_ok(int(steps), float(dt)) else 0


def _k(steps):
    return max(1, min(steps, _K_MAX))


def stencil(grid, other, steps, dt):
    """grid、other 是同形狀的兩個 buffer(ping-pong);回傳第 steps 步結果所在的那個。"""
    if steps <= 0:
        return grid
    H, W = grid.shape
    K, mix = _k(steps), _mix(steps, dt)
    if not mix and (K == 1 or H * W < _TB_MIN_CELLS):
        which = _lib.lf_stencil(grid.data_ptr(), other.data_ptr(), H, W, steps, dt, _stream())
    else:
        which = _lib.lf_tb_stencil(grid.data_ptr(), other.data_ptr(), H, W, steps, dt, K, mix,
                                   _stream())
    return other if which else grid


def _to_dev(a, dtype):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=dtype)).to(_DEV)


# ---------------------------------------------------------------------------
# D2H 用的 pinned host buffer 池:回傳的 numpy array 直接是 pinned 記憶體的 view。
# 第一次遇到某個大小時就一次配好 _PIN_PER_SIZE 個(配置發生在 warmup,不在計時的呼叫裡)。
# buffer 只有在使用者已經丟掉之前的結果(refcount 回到只剩池子)時才重用,所以不會覆蓋使用者
# 還拿著的輸出;全部被占用時退回一般 np.empty。
# ---------------------------------------------------------------------------
_PIN_POOL = {}
_PIN_PER_SIZE = 4
_PIN_CAP = 1 << 30            # pinned host 記憶體總上限(8 GB RAM 的機器)
_PIN_BYTES = 0


def _host_out(n):
    """回傳 (pinned torch tensor, numpy array);沒有可重用的 buffer 時回傳 None。

    numpy array 建在一個 ctypes 物件上,使用者手上的 array 和它所有 view 都持有這個 ctypes
    物件,所以它的 refcount 回到「只有池子」時 buffer 才能重用。
    """
    global _PIN_BYTES
    pool = _PIN_POOL.get(n)
    if pool is None:
        pool = _PIN_POOL[n] = []
        while len(pool) < _PIN_PER_SIZE and _PIN_BYTES + 8 * n <= _PIN_CAP:
            t = torch.empty(n, dtype=torch.float64, pin_memory=True)
            pool.append([t, (ctypes.c_double * n).from_address(t.data_ptr())])
            _PIN_BYTES += 8 * n
    for ent in pool:
        if sys.getrefcount(ent[1]) == 2:      # pool 裡的 list + getrefcount 參數
            return ent[0], np.frombuffer(ent[1], dtype=np.float64)
    return None


def d2h_async(t):
    """把 D2H 排進 current stream;同步之後回傳的 numpy array 才有值。"""
    shape = tuple(t.shape)
    got = _host_out(t.numel()) if t.numel() > 0 else None
    if got is None:
        out = np.empty(shape, dtype=np.float64)
        torch.from_numpy(out).copy_(t)
        return out
    buf, arr = got
    buf.copy_(t.reshape(-1), non_blocking=True)
    return arr.reshape(shape)


# ---------------------------------------------------------------------------
# Time-skewed pipeline:把 grid 切成 B 條 row band,H2D(side stream)、stencil(每條 band
# 一個 stream)、D2H(out stream)重疊。第 b 條 band 在第 s 步算 [b0 - s, b0 + h - s) 列
# (平行四邊形),只依賴自己和前一條 band 每一步最上面兩列(frontier buffer);band 0 的週期
# 邊界三角形 [-s, s) 留到最後算。每格只算一次、算式和輸入都和整張格子一起算相同,結果逐位元
# 相同(kernels.cu 1b 有完整說明)。B 由一個簡單的時間模型挑,B = 1 就是不切。
# ---------------------------------------------------------------------------
_BW_IN = _BW_OUT = None       # 實測的 H2D / D2H 頻寬(B/s),第一次 solve() 時量,見 _measure_bw
_CELL = 2.3e-11               # 每格每步的 stencil 時間,全 FP64(V100 150 W 下持續跑的實測值)
_CELL_MIX = 1.35e-11          # 同上,FP32 反應項
_LAUNCH = 1.0e-5              # 每個 K 步 launch 的額外時間(halo 起始段、最後一波 block,實測)
_ATTN = 1.4e-12               # attention 時間 / (N^2 max(D, 16)),V100 實測;stencil 要等它算完


def _bands(H, B):
    h = -(-H // B)
    return [(b0, min(h, H - b0)) for b0 in range(0, H, h)]


def _model(H, W, S, dt, B, t_attn):
    row_in, row_out = W * 8 / _BW_IN, W * 8 / _BW_OUT
    cell = _CELL_MIX if _mix(S, dt) else _CELL
    launch = -(-S // _k(S)) * _LAUNCH          # 一個區域的所有 launch
    if B == 1:
        return max(H * row_in, t_attn) + cell * H * W * S + launch + H * row_out
    t_in = de = 0.0
    ce = t_attn                                    # scatter 要用 attention 的結果
    for b0, h in _bands(H, B):
        t_in += h * row_in
        ce = max(ce, t_in) + cell * h * W * S + launch
        de = max(de, ce) + h * row_out
    ce += cell * S * S * W + launch                # R0
    return max(de, ce) + 2 * S * row_out


def _measure_bw():
    """量一次這張卡實際的 H2D(pageable,和 solve 用的路徑相同)和 D2H(pinned)頻寬。x4 和
    x16 link 差數倍,寫死常數會讓 band 數選錯。只在第一次 solve() 時跑(warmup,不計時),
    只影響速度。"""
    global _BW_IN, _BW_OUT
    n = 4 << 20                                    # 32 MiB
    host = np.ones(n)
    dev = torch.empty(n, dtype=torch.float64, device=_DEV)
    pin = torch.empty(n, dtype=torch.float64, pin_memory=True)
    src = torch.from_numpy(host)
    t_in, t_out = [], []
    for it in range(4):                            # 第一次不算(暖機),其餘取中位數
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dev.copy_(src)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pin.copy_(dev, non_blocking=True)
        torch.cuda.synchronize()
        if it:
            t_in.append(t1 - t0)
            t_out.append(time.perf_counter() - t1)
    t_in, t_out = sorted(t_in)[1], sorted(t_out)[1]
    _BW_IN, _BW_OUT = 8 * n / t_in, 8 * n / t_out


def _plan(H, W, S, dt, N, D, tc):
    """band 數 B;H2D 和 attention 重疊,所以 attention 越久,切 band 能藏的傳輸越少。"""
    if S <= 0 or H * W < (1 << 18):
        return 1
    t_attn = (_ATTN_TC if tc else _ATTN) * N * N * max(D, 16)
    best_t, best_b = _model(H, W, S, dt, 1, t_attn), 1
    for B in (2, 3, 4, 5, 6, 8, 10, 12, 16):
        bands = _bands(H, B)
        if len(bands) < 2 or min(h for _, h in bands) < 2 * S + 2:
            continue
        t = _model(H, W, S, dt, B, t_attn)
        if t < best_t:
            best_t, best_b = t, B
    return best_b


_ATTN_TC = 0.5e-12            # 同 _ATTN,Tensor Core 路徑
_SIDE = _OUT = _MAIN = None
_BAND = []                    # 每條 band 一個 stream(band 之間可同時跑,見下)


def _streams():
    global _SIDE, _OUT, _MAIN
    if _MAIN is None:
        _MAIN, _SIDE, _OUT = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    return _MAIN, _SIDE, _OUT


def _band_streams(n):
    while len(_BAND) < n:
        _BAND.append(torch.cuda.Stream())
    return _BAND[:n]


def _solve_banded(src, cd, energy, S, dt, B, g0, g1, main, side, out, got):
    """band b 的 kernel 在自己的 stream 上;它的第 c 個 launch 只等 band b-1 的第 c 個 launch
    (kernels.cu 1b 的 event),所以 band 一到就開始算,和前面還沒算完的 band 同時佔用 GPU,
    不必等前一條 band 全部算完。"""
    g_host, g_arr = got
    H, W = src.shape
    K, mix = _k(S), _mix(S, dt)
    fin = g1 if (-(-S // K) & 1) else g0           # 第 S 步的結果在哪個 buffer(每個 launch 換一次)
    N = cd.shape[0]
    bands = _bands(H, B)
    nb = len(bands)
    # frontier buffer(kernels.cu 1b):fb[b] 存 band b 每一步最上面兩列,fb[nb] 存 band 0 最下面兩列
    fb = torch.empty((nb + 1, (S + 1) * 2 * W), dtype=torch.float64, device=_DEV)
    fp = [fb[j].data_ptr() for j in range(nb + 1)]

    def emit(stream, r0, r1):                      # 最終列 [r0, r1) 算好了 -> D2H
        out.wait_stream(stream)
        with torch.cuda.stream(out):
            g_host[r0 * W:r1 * W].copy_(fin[r0:r1].reshape(-1), non_blocking=True)

    for b, (b0, h), bs in zip(range(nb), bands, _band_streams(nb)):
        with torch.cuda.stream(side):
            g0[b0:b0 + h].copy_(torch.from_numpy(src[b0:b0 + h]), non_blocking=True)
        bs.wait_stream(side)
        bs.wait_stream(main)                       # energy、main 上新配的 buffer
        sb = ctypes.c_void_p(bs.cuda_stream)
        if N:
            _lib.lf_scatter_rows(g0.data_ptr(), cd.data_ptr(), energy.data_ptr(), N, W, b0, b0 + h, sb)
        _lib.lf_tb_band(g0.data_ptr(), g1.data_ptr(), fp[b - 1] if b else None, fp[b], fp[nb],
                        H, W, 0 if b == 0 else 1, b0, h, S, dt, K, mix, b, nb, sb)
        if b == 0:
            emit(bs, S, h - S)
        else:
            emit(bs, b0 - S, b0 + h - S)
    _lib.lf_tb_band(g0.data_ptr(), g1.data_ptr(), fp[nb - 1], None, fp[nb],
                    H, W, 2, 0, 0, S, dt, K, mix, -1, nb, ctypes.c_void_p(main.cuda_stream))   # R0
    emit(main, H - S, H)
    emit(main, 0, S)
    out.synchronize()
    return g_arr.reshape(H, W)


def solve(P, M, grid, coords, steps, dt):
    if _BW_IN is None:
        _measure_bw()
    main, side, out = _streams()
    H, W = grid.shape
    S, dt = int(steps), float(dt)
    src = np.ascontiguousarray(grid, dtype=np.float64)
    with torch.cuda.stream(main):
        Pd = _to_dev(P, np.float64)
        Md = _to_dev(M, np.float64)
        N, D = P.shape
        tc, tca = _use_tc(N, D), None
        if tc:                                     # 抽樣估 Gmax:只用來選頭/尾門檻和路徑
            rt = energy_budget(1.02 * float(np.abs(src[::max(1, H // 64), ::max(1, W // 64)]).max()), S, dt)
            tc = rt > _TC_RMIN
        T = Pd @ Md
        if tc:
            tca = TcAttention(Pd, T, math.sqrt(D), rt)      # 粗算先排進 GPU
        cd = _to_dev(coords, np.int64)
        B = _plan(H, W, S, dt, N, D, tc)
        got = _host_out(H * W) if B > 1 else None
        if got is None:
            B = 1
        # grid 的 device buffer 在 attention 之前配好,side stream 只需等到這裡(新配的記憶體
        # 可能剛被 main 上的舊工作用過),grid 的 H2D 就能和 attention 重疊。
        g0 = torch.empty((H, W), dtype=torch.float64, device=_DEV)
        g1 = torch.empty((H, W), dtype=torch.float64, device=_DEV) if S > 0 else None
        side.wait_stream(main)
        if tca is not None:
            if tca.worth_it():
                tca.run()
            else:
                tca = None
        if tca is None:
            energy = _attention_fp64(Pd, T, math.sqrt(D))      # 只排進 GPU,不等它算完
        else:                                      # GPU 算 attention 時,host 算精確的 Gmax
            lo, hi = torch.aminmax(torch.from_numpy(src))
            energy = tca.finish(energy_budget(max(abs(lo.item()), abs(hi.item())), S, dt))

        def rest():                                # grid H2D + scatter + stencil + D2H
            if B > 1:
                e_host = d2h_async(energy)
                return _solve_banded(src, cd, energy, S, dt, B, g0, g1, main, side, out, got), e_host
            with torch.cuda.stream(side):
                g0.copy_(torch.from_numpy(src), non_blocking=True)
            main.wait_stream(side)
            scatter_add(g0, cd, energy)
            e_host = d2h_async(energy)
            return d2h_async(stencil(g0, g1, S, dt)), e_host

        g_host, e_host = rest()
        main.synchronize()
        # 先假設每一列都通過誤差上界,後面的工作直接排進 GPU,不讓 GPU 等 host;最後才看有沒有
        # 沒通過的列。有的話(生成器的輸入很少發生)重算那些列,再從原始 grid 重做一次。
        if tca is not None and tca.repair():
            g_host, e_host = rest()
            main.synchronize()
    err = _lib.lf_last_error()
    if err:
        raise RuntimeError(f"CUDA kernel launch failed (cudaError {err})")
    return g_host, e_host
