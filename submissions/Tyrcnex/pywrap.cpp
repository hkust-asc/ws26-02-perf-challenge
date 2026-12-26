#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>

#include "legacyflow.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

static constexpr size_t MIN_PINNED_BYTES = 1u << 20;      // 1 MiB
static constexpr size_t MAX_PINNED_BYTES = 256u << 20;    // 256 MiB
static constexpr size_t PREALLOC_BYTES   = 36u << 20;     // 36 MiB (fits 2048x2048 f64)
static constexpr size_t PREALLOC_COUNT   = 4;
static constexpr size_t MAX_POOL_SLOTS   = 6;
static constexpr const char* PINNED_CAP_NAME = "lf_pinned_out";

struct PinnedBuf {
    void* ptr;
    size_t cap_bytes;
};

static std::mutex g_pool_mtx;
static std::mutex g_solve_mtx;
static std::vector<PinnedBuf> g_free_pool;
static std::atomic<bool> g_pool_alive{false};
static std::vector<int64_t> g_coords_scratch;

static inline bool is_pinned_disabled() {
    const char* env = std::getenv("LF_NO_PINNED_OUT");
    return (env != nullptr && env[0] == '1' && env[1] == '\0');
}

static inline void prefault_bytes(void* ptr, size_t nbytes) {
    volatile char* p = static_cast<volatile char*>(ptr);
    for (size_t off = 0; off < nbytes; off += 4096) {
        p[off] = 0;
    }
    if (nbytes > 0) {
        p[nbytes - 1] = 0;
    }
}

static void recycle_pinned_buf(void* ptr, size_t cap_bytes) {
    if (!ptr) return;
    if (!g_pool_alive.load(std::memory_order_acquire)) {
        lf_free_pinned_output(ptr, cap_bytes);
        return;
    }
    PinnedBuf to_free{nullptr, 0};
    {
        std::lock_guard<std::mutex> lk(g_pool_mtx);
        if (!g_pool_alive.load(std::memory_order_acquire)) {
            to_free = {ptr, cap_bytes};
        } else if (g_free_pool.size() < MAX_POOL_SLOTS) {
            g_free_pool.push_back({ptr, cap_bytes});
        } else {
            size_t min_idx = 0;
            for (size_t i = 1; i < g_free_pool.size(); ++i) {
                if (g_free_pool[i].cap_bytes < g_free_pool[min_idx].cap_bytes) {
                    min_idx = i;
                }
            }
            if (cap_bytes > g_free_pool[min_idx].cap_bytes) {
                to_free = g_free_pool[min_idx];
                g_free_pool[min_idx] = {ptr, cap_bytes};
            } else {
                to_free = {ptr, cap_bytes};
            }
        }
    }
    if (to_free.ptr) {
        lf_free_pinned_output(to_free.ptr, to_free.cap_bytes);
    }
}

static void pinned_capsule_destructor(PyObject* cap) {
    void* ptr = PyCapsule_GetPointer(cap, PINNED_CAP_NAME);
    if (!ptr) {
        PyErr_Clear();
        return;
    }
    size_t cap_bytes = reinterpret_cast<size_t>(PyCapsule_GetContext(cap));
    recycle_pinned_buf(ptr, cap_bytes);
}

// Caller MUST hold the GIL.
static PyObject* alloc_out_grid(npy_intp H, npy_intp W, int* out_pinned) {
    npy_intp dims[2] = {H, W};
    const size_t n_grid = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t nbytes = n_grid * sizeof(double);

    if (is_pinned_disabled() || nbytes < MIN_PINNED_BYTES || nbytes > MAX_PINNED_BYTES) {
        *out_pinned = 0;
        return PyArray_EMPTY(2, dims, NPY_DOUBLE, 0);
    }

    void* ptr = nullptr;
    size_t cap_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_pool_mtx);
        // Best-fit search among free pooled buffers (smallest cap_bytes >= nbytes).
        size_t best_idx = g_free_pool.size();
        for (size_t i = 0; i < g_free_pool.size(); ++i) {
            if (g_free_pool[i].cap_bytes >= nbytes) {
                if (best_idx == g_free_pool.size() ||
                    g_free_pool[i].cap_bytes < g_free_pool[best_idx].cap_bytes) {
                    best_idx = i;
                }
            }
        }
        if (best_idx < g_free_pool.size()) {
            ptr = g_free_pool[best_idx].ptr;
            cap_bytes = g_free_pool[best_idx].cap_bytes;
            g_free_pool.erase(g_free_pool.begin() + static_cast<std::ptrdiff_t>(best_idx));
        } else {
            ptr = lf_alloc_pinned_output(nbytes);
            if (!ptr && !g_free_pool.empty()) {
                for (const auto& b : g_free_pool) {
                    lf_free_pinned_output(b.ptr, b.cap_bytes);
                }
                g_free_pool.clear();
                ptr = lf_alloc_pinned_output(nbytes);
            }
            if (ptr) {
                cap_bytes = nbytes;
            }
        }
    }

    if (!ptr) {
        *out_pinned = 0;
        return PyArray_EMPTY(2, dims, NPY_DOUBLE, 0);
    }

    PyObject* cap = PyCapsule_New(ptr, PINNED_CAP_NAME, pinned_capsule_destructor);
    if (!cap) {
        recycle_pinned_buf(ptr, cap_bytes);
        return nullptr;
    }
    if (PyCapsule_SetContext(cap, reinterpret_cast<void*>(cap_bytes)) < 0) {
        Py_DECREF(cap);
        return nullptr;
    }

    PyArray_Descr* descr = PyArray_DescrFromType(NPY_DOUBLE);
    if (!descr) {
        Py_DECREF(cap);
        return nullptr;
    }

    PyObject* arr = PyArray_NewFromDescr(
        &PyArray_Type, descr, 2, dims, nullptr,
        ptr, NPY_ARRAY_CARRAY, nullptr);
    if (!arr) {
        Py_DECREF(cap);
        return nullptr;
    }

    // PyArray_SetBaseObject steals our reference to cap on both success and failure.
    if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(arr), cap) < 0) {
        Py_DECREF(arr);
        return nullptr;
    }

    *out_pinned = 1;
    return arr;
}

static inline PyArrayObject* as_c_array_fast(PyObject* obj, int typenum, bool* owned) {
    if (PyArray_Check(obj)) {
        PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(obj);
        if (PyArray_TYPE(arr) == typenum &&
            PyArray_ISCARRAY_RO(arr) &&
            PyArray_ISNOTSWAPPED(arr)) {
            *owned = false;
            return arr;
        }
    }
    PyObject* converted = PyArray_FROM_OTF(
        obj, typenum, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!converted) return nullptr;
    *owned = true;
    return reinterpret_cast<PyArrayObject*>(converted);
}

static PyObject* py_shutdown(PyObject* /*self*/, PyObject* /*args*/) {
    g_pool_alive.store(false, std::memory_order_release);
    std::vector<PinnedBuf> leftover;
    {
        std::lock_guard<std::mutex> lk(g_pool_mtx);
        leftover.swap(g_free_pool);
    }
    for (const auto& b : leftover) {
        lf_free_pinned_output(b.ptr, b.cap_bytes);
    }
    lf_shutdown();
    Py_RETURN_NONE;
}

static PyObject* py_solve(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames) {

    PyObject* obj_P = nullptr;
    PyObject* obj_M = nullptr;
    PyObject* obj_grid = nullptr;
    PyObject* obj_coords = nullptr;
    PyObject* obj_steps = nullptr;
    PyObject* obj_dt = nullptr;

    if (kwnames == nullptr && nargs == 6) {
        obj_P = args[0];
        obj_M = args[1];
        obj_grid = args[2];
        obj_coords = args[3];
        obj_steps = args[4];
        obj_dt = args[5];
    } else {
        static const char* const kwlist[6] = {"P", "M", "grid", "coords", "steps", "dt"};
        PyObject* parsed[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        if (nargs > 6) {
            PyErr_SetString(PyExc_TypeError, "solve() takes at most 6 positional arguments");
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < nargs; ++i) parsed[i] = args[i];
        if (kwnames != nullptr) {
            const Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
            for (Py_ssize_t k = 0; k < nkw; ++k) {
                const char* kname = PyUnicode_AsUTF8(PyTuple_GET_ITEM(kwnames, k));
                if (!kname) return nullptr;
                int matched = -1;
                for (int j = 0; j < 6; ++j) {
                    if (std::strcmp(kname, kwlist[j]) == 0) {
                        matched = j;
                        break;
                    }
                }
                if (matched < 0) {
                    PyErr_Format(PyExc_TypeError, "solve() got an unexpected keyword argument '%s'", kname);
                    return nullptr;
                }
                if (parsed[matched] != nullptr) {
                    PyErr_Format(PyExc_TypeError, "solve() got multiple values for argument '%s'", kname);
                    return nullptr;
                }
                parsed[matched] = args[nargs + k];
            }
        }
        for (int j = 0; j < 6; ++j) {
            if (parsed[j] == nullptr) {
                PyErr_Format(PyExc_TypeError, "solve() missing required argument '%s'", kwlist[j]);
                return nullptr;
            }
        }
        obj_P = parsed[0];
        obj_M = parsed[1];
        obj_grid = parsed[2];
        obj_coords = parsed[3];
        obj_steps = parsed[4];
        obj_dt = parsed[5];
    }

    bool owned_P = false, owned_M = false, owned_grid = false, owned_coords = false;
    PyArrayObject* arr_P = nullptr;
    PyArrayObject* arr_M = nullptr;
    PyArrayObject* arr_grid = nullptr;
    PyArrayObject* arr_coords = nullptr;
    const int32_t* coords_i32_ptr = nullptr;

    auto cleanup = [&]() {
        if (owned_P && arr_P) Py_DECREF(arr_P);
        if (owned_M && arr_M) Py_DECREF(arr_M);
        if (owned_grid && arr_grid) Py_DECREF(arr_grid);
        if (owned_coords && arr_coords) Py_DECREF(arr_coords);
    };

    arr_P = as_c_array_fast(obj_P, NPY_DOUBLE, &owned_P);
    if (!arr_P) { cleanup(); return nullptr; }
    arr_M = as_c_array_fast(obj_M, NPY_DOUBLE, &owned_M);
    if (!arr_M) { cleanup(); return nullptr; }
    arr_grid = as_c_array_fast(obj_grid, NPY_DOUBLE, &owned_grid);
    if (!arr_grid) { cleanup(); return nullptr; }

    // Fast path for contiguous int64 OR int32 coords without allocating a NumPy copy.
    if (PyArray_Check(obj_coords)) {
        PyArrayObject* carr = reinterpret_cast<PyArrayObject*>(obj_coords);
        if (PyArray_ISCARRAY_RO(carr) && PyArray_ISNOTSWAPPED(carr)) {
            const int ctype = PyArray_TYPE(carr);
            if (ctype == NPY_INT64) {
                arr_coords = carr;
                owned_coords = false;
            } else if (ctype == NPY_INT32) {
                arr_coords = carr;
                owned_coords = false;
                coords_i32_ptr = static_cast<const int32_t*>(PyArray_DATA(carr));
            }
        }
    }
    if (!arr_coords) {
        arr_coords = as_c_array_fast(obj_coords, NPY_INT64, &owned_coords);
        if (!arr_coords) { cleanup(); return nullptr; }
    }

    if (PyArray_NDIM(arr_P) != 2 || PyArray_NDIM(arr_M) != 2 ||
        PyArray_NDIM(arr_grid) != 2 || PyArray_NDIM(arr_coords) != 2) {
        cleanup();
        PyErr_SetString(PyExc_ValueError, "Incompatible particle, metric, grid or coordinate dimensions");
        return nullptr;
    }

    const npy_intp N = PyArray_DIM(arr_P, 0);
    const npy_intp D = PyArray_DIM(arr_P, 1);
    const npy_intp H = PyArray_DIM(arr_grid, 0);
    const npy_intp W = PyArray_DIM(arr_grid, 1);

    if (D == 0 || H == 0 || W == 0 ||
        PyArray_DIM(arr_M, 0) != D || PyArray_DIM(arr_M, 1) != D ||
        PyArray_DIM(arr_coords, 0) != N || PyArray_DIM(arr_coords, 1) != 2) {
        cleanup();
        PyErr_SetString(PyExc_ValueError, "Incompatible particle, metric, grid or coordinate dimensions");
        return nullptr;
    }

    const long steps_l = PyLong_AsLong(obj_steps);
    if (steps_l == -1 && PyErr_Occurred()) { cleanup(); return nullptr; }
    const int steps = static_cast<int>(steps_l);

    const double dt = PyFloat_AsDouble(obj_dt);
    if (dt == -1.0 && PyErr_Occurred()) { cleanup(); return nullptr; }

    int out_pinned = 0;
    PyObject* out_grid_obj = alloc_out_grid(H, W, &out_pinned);
    if (!out_grid_obj) { cleanup(); return nullptr; }

    npy_intp dim_n = N;
    PyObject* out_energy_obj = PyArray_EMPTY(1, &dim_n, NPY_DOUBLE, 0);
    if (!out_energy_obj) {
        Py_DECREF(out_grid_obj);
        cleanup();
        return nullptr;
    }

    const double* P_ptr = static_cast<const double*>(PyArray_DATA(arr_P));
    const double* M_ptr = static_cast<const double*>(PyArray_DATA(arr_M));
    const double* grid_ptr = static_cast<const double*>(PyArray_DATA(arr_grid));
    const int64_t* coords_i64_ptr = coords_i32_ptr
        ? nullptr
        : static_cast<const int64_t*>(PyArray_DATA(arr_coords));
    double* out_grid_ptr = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_grid_obj)));
    double* out_energy_ptr = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_energy_obj)));

    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    {
        std::lock_guard<std::mutex> lk(g_solve_mtx);
        const int64_t* coords_ptr = coords_i64_ptr;
        if (coords_i32_ptr != nullptr) {
            const size_t c_elems = static_cast<size_t>(N) * 2;
            if (g_coords_scratch.size() < c_elems) {
                g_coords_scratch.resize(c_elems);
            }
            int64_t* dst = g_coords_scratch.data();
            for (size_t i = 0; i < c_elems; ++i) {
                dst[i] = static_cast<int64_t>(coords_i32_ptr[i]);
            }
            coords_ptr = dst;
        }
        rc = lf_solve_ex(
            P_ptr, M_ptr, grid_ptr, coords_ptr,
            static_cast<int>(N), static_cast<int>(D),
            static_cast<int>(H), static_cast<int>(W),
            steps, dt,
            out_grid_ptr, out_energy_ptr, out_pinned);
    }
    Py_END_ALLOW_THREADS

    cleanup();

    if (rc != 0) {
        Py_DECREF(out_grid_obj);
        Py_DECREF(out_energy_obj);
        PyErr_Format(PyExc_RuntimeError, "lf_solve_ex failed with code %d", rc);
        return nullptr;
    }

    PyObject* ret = PyTuple_New(2);
    if (!ret) {
        Py_DECREF(out_grid_obj);
        Py_DECREF(out_energy_obj);
        return nullptr;
    }
    PyTuple_SET_ITEM(ret, 0, out_grid_obj);
    PyTuple_SET_ITEM(ret, 1, out_energy_obj);
    return ret;
}

static PyMethodDef LegacyFlowMethods[] = {
    {"solve", reinterpret_cast<PyCFunction>(py_solve), METH_FASTCALL | METH_KEYWORDS,
     "Execute LegacyFlow solve directly via CPython/NumPy C-API with pinned output pool."},
    {"shutdown", py_shutdown, METH_NOARGS,
     "Release pooled pinned buffers and mark runtime inactive before exit."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef legacyflow_module = {
    PyModuleDef_HEAD_INIT,
    "_legacyflow",
    "C++/CUDA LegacyFlow CPython extension",
    -1,
    LegacyFlowMethods
};

}  // namespace

PyMODINIT_FUNC PyInit__legacyflow(void) {
    import_array();

    const int rc = lf_init();
    if (rc != 0) {
        PyErr_Format(PyExc_RuntimeError, "lf_init failed with code %d", rc);
        return nullptr;
    }

    PyObject* m = PyModule_Create(&legacyflow_module);
    if (!m) return nullptr;

    g_pool_alive.store(true, std::memory_order_release);

    // Pre-allocate and pre-fault 2 x 36 MiB pinned output buffers at import time
    // to eliminate Trial 1-2 cudaHostAlloc / page-fault spikes.
    if (!is_pinned_disabled()) {
        std::lock_guard<std::mutex> lk(g_pool_mtx);
        g_free_pool.reserve(MAX_POOL_SLOTS);
        for (size_t i = 0; i < PREALLOC_COUNT; ++i) {
            void* ptr = lf_alloc_pinned_output(PREALLOC_BYTES);
            if (!ptr) break;
            prefault_bytes(ptr, PREALLOC_BYTES);
            g_free_pool.push_back({ptr, PREALLOC_BYTES});
        }
    }

    return m;
}
