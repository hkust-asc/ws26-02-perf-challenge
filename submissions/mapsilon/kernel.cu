// LegacyFlow kernels: `tile` for the stencil, `attention_<width>` for attention.

// The new value of one cell, from its old value and its four neighbours.
__device__ double update(double c, double up, double down, double left, double right, double dt) {
    double lap = up + down + left + right - 4.0 * c;
    return c + dt * (0.2 * lap - 0.1 * tanh(c) + 0.05 * sin(c));
}

// Up to K time steps in one launch. A block owns BX x BY cells and loads K extra cells on every side.
const int K = 4, BX = 56, BY = 24;
const int SX = BX + 2 * K, SY = BY + 2 * K;             // the tile with its halo: 64 x 32

// v as a place in a ring of n: works for negative numbers, and for grids smaller than a tile.
__device__ int wrap(int v, int n) {
    v %= n;
    return v < 0 ? v + n : v;
}

extern "C" __global__ void tile(const double* in, double* out, int H, int W, int steps, double dt) {
    __shared__ double first[SY][SX], second[SY][SX];
    double (*a)[SX] = first;                            // the newest values
    double (*b)[SX] = second;                           // where the next step goes
    int top = blockIdx.y * BY - K;                      // the grid row of the tile's row 0
    int side = blockIdx.x * BX - K;                     // the grid column of the tile's column 0

    // Load the tile with its halo.
    for (int y = threadIdx.y; y < SY; y += blockDim.y)
        for (int x = threadIdx.x; x < SX; x += blockDim.x)
            a[y][x] = in[wrap(top + y, H) * W + wrap(side + x, W)];
    __syncthreads();

    for (int s = 1; s <= steps; s++) {
        for (int y = threadIdx.y; y < SY; y += blockDim.y)
            for (int x = threadIdx.x; x < SX; x += blockDim.x) {
                // Can this cell be computed in step s? It must be at least s cells away from every edge.
                // Add your code here.
                bool known = y >= s && y < SY - s && x >= s && x < SX - s;

                // Its new value: read from a, write to b.
                // Add your code here.
                if (known) b[y][x] = update(a[y][x], a[y - 1][x], a[y + 1][x], a[y][x - 1], a[y][x + 1], dt);
            }

        // Nobody may go on before everybody has finished this step.
        // Add your code here.
        __syncthreads();
        double (*t)[SX] = a; a = b; b = t;              // swap the two tiles
    }

    // Write the cells that this block owns, not the halo.
    for (int y = threadIdx.y; y < SY; y += blockDim.y)
        for (int x = threadIdx.x; x < SX; x += blockDim.x) {
            bool mine = y >= K && y < K + BY && x >= K && x < K + BX;
            int row = top + y, col = side + x;
            if (mine && row < H && col < W) out[row * W + col] = a[y][x];
        }
}

const int ROWS = 32, KEYS = 32;                         // rows per block, keys per tile
const double NOTHING = -1e300;                          // smaller than any score

// The largest value among the 16 threads with the same ty. All 16 threads get the answer.
__device__ double lanes_max(double v) {
    for (int far = 8; far > 0; far /= 2) v = fmax(v, __shfl_xor_sync(0xffffffff, v, far));
    return v;
}

// The sum over the 16 threads with the same ty. All 16 threads get the answer.
__device__ double lanes_sum(double v) {
    for (int far = 8; far > 0; far /= 2) v += __shfl_xor_sync(0xffffffff, v, far);
    return v;
}

// Add this thread's four scores of the tile to s. It has rows ty, ty + 16 and keys tx, tx + 16.
template <int D>
__device__ void tile_scores(const double (*q)[D], const double (*key)[D], int ty, int tx, double s[2][2]) {
    for (int d = 0; d < D; d++)
        for (int r = 0; r < 2; r++)
            for (int k = 0; k < 2; k++)
                // One more product of the sum.
                // Add your code here.
                s[r][k] += q[ty + 16 * r][d] * key[tx + 16 * k][d];
}

// Take one tile into the softmax of one row. This thread has the scores s0 and s1 of that row.
__device__ void update_row(double s0, double s1, double& best, double& total, double& shrink, double& w0, double& w1) {
    // The largest score so far: the old one, or one of the 32 new ones.
    // Add your code here.
    double newest = fmax(best, lanes_max(fmax(s0, s1)));

    // The factor that corrects all earlier weights.
    // Add your code here.
    shrink = exp(best - newest);

    // The weights of this thread's two keys.
    // Add your code here.
    w0 = exp(s0 - newest);
    w1 = exp(s1 - newest);

    // Correct the old total, and add the 32 new weights.
    // Add your code here.
    total = total * shrink + lanes_sum(w0 + w1);
    best = newest;
}

// Add one tile to this thread's part of the mixture: rows ty + 16 r, columns tx + 16 c.
template <int D>
__device__ void add_tile(const double (*w)[KEYS], const double (*key)[D], int ty, int tx, double mix[2][D / 16]) {
    for (int j = 0; j < KEYS; j++)
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < D / 16; c++)
                // The weight of key j for my row, times my column of key j.
                // Add your code here.
                mix[r][c] += w[ty + 16 * r][j] * key[j][tx + 16 * c];
}

template <int D>
__device__ void attention(const double* Q, const double* P, double* energy, int N) {
    // Shared memory for the block: its rows, one tile of keys, and the weights.
    extern __shared__ double room[];                    // the size is given at the launch
    double (*q)[D] = (double (*)[D]) room;
    double (*key)[D] = q + ROWS;
    double (*w)[KEYS] = (double (*)[KEYS]) (key + KEYS);

    const int tx = threadIdx.x, ty = threadIdx.y, me = ty * 16 + tx;
    const int row0 = blockIdx.x * ROWS;                 // the first row of this block

    // Load the rows. The 256 threads share the ROWS * D numbers. Behind the last row: zeros.
    for (int i = me; i < ROWS * D; i += 256)
        q[i / D][i % D] = row0 + i / D < N ? Q[(row0 + i / D) * D + i % D] : 0.0;

    double best[2] = {NOTHING, NOTHING}, total[2] = {0, 0}, mix[2][D / 16];
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < D / 16; c++) mix[r][c] = 0;

    for (int first = 0; first < N; first += KEYS) {     // one tile of keys after the other
        __syncthreads();                                // everybody is done with the last tile
        for (int i = me; i < KEYS * D; i += 256)
            key[i / D][i % D] = first + i / D < N ? P[(first + i / D) * D + i % D] : 0.0;
        __syncthreads();                                // the tile (and at first the rows) is loaded

        double s[2][2] = {{0, 0}, {0, 0}};
        tile_scores<D>(q, key, ty, tx, s);

        for (int r = 0; r < 2; r++) {
            for (int k = 0; k < 2; k++)
                if (first + tx + 16 * k >= N) s[r][k] = NOTHING;      // no such key: weight 0
            double shrink, w0, w1;
            update_row(s[r][0], s[r][1], best[r], total[r], shrink, w0, w1);
            for (int c = 0; c < D / 16; c++) mix[r][c] *= shrink;     // correct the old mixture
            w[ty + 16 * r][tx] = w0;
            w[ty + 16 * r][tx + 16] = w1;
        }
        __syncthreads();                                // all weights are written

        add_tile<D>(w, key, ty, tx, mix);
    }

    // The energy of a row: divide by the total, square, and add up all columns.
    for (int r = 0; r < 2; r++) {
        double e = 0;
        for (int c = 0; c < D / 16; c++) {
            double u = mix[r][c] / total[r];
            e += u * u;
        }
        e = lanes_sum(e);                               // the columns are spread over 16 threads
        int row = row0 + ty + 16 * r;
        if (tx == 0 && row < N) energy[row] = e;        // one thread per row writes the result
    }
}

// One kernel for each number of features: attention_16, attention_32, ...
#define KERNEL(D) extern "C" __global__ void attention_##D(const double* Q, const double* P, double* energy, int N) { attention<D>(Q, P, energy, N); }
KERNEL(16) KERNEL(32) KERNEL(48) KERNEL(64) KERNEL(96) KERNEL(128)
