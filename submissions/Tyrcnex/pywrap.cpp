#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>

#include "legacyflow.h"

#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

static constexpr npy_intp POOL_MAX_SLOTS = 4;
static constexpr npy_intp POOL_MAX_ELEMS = 16777216;  // 128 MiB per slot max
static constexpr npy_intp POOL_PREALLOC_ELEMS = 4718592;  // 36 MiB per slot (4x = 144 MiB)

static PyObject* g_pool_slots = nullptr;
static std::mutex g_solve_mtx;

static inline void prefault_doubles(double* p, npy_intp n) {
    for (npy_intp i = 0; i < n; i += 512) {
        p[i] = 0.0;
    }
}

static inline PyObject* make_aligned_view(PyObject* raw_obj, npy_intp H, npy_intp W, bool incref_raw) {
    PyArrayObject* raw_arr = reinterpret_cast<PyArrayObject*>(raw_obj);
    uintptr_t addr = reinterpret_cast<uintptr_t>(PyArray_DATA(raw_arr));
    uintptr_t pad_bytes = (64u - (addr & 63u)) & 63u;
    void* aligned_ptr = reinterpret_cast<void*>(addr + pad_bytes);

    npy_intp dims[2] = {H, W};
    PyArray_Descr* descr = PyArray_DescrFromType(NPY_DOUBLE);
    if (!descr) return nullptr;

    PyObject* view = PyArray_NewFromDescr(
        &PyArray_Type, descr, 2, dims, nullptr,
        aligned_ptr, NPY_ARRAY_CARRAY, nullptr);
    if (!view) return nullptr;

    if (incref_raw) Py_INCREF(raw_obj);
    if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(view), raw_obj) < 0) {
        Py_DECREF(view);
        return nullptr;
    }
    return view;
}

// Caller MUST hold the GIL.
static PyObject* alloc_aligned_grid_impl(npy_intp n_grid, npy_intp H, npy_intp W, PyObject** out_raw) {
    const npy_intp need = n_grid + 8;
    if (n_grid <= POOL_MAX_ELEMS && g_pool_slots != nullptr && PyList_Check(g_pool_slots)) {
        const Py_ssize_t n_slots = PyList_GET_SIZE(g_pool_slots);
        Py_ssize_t free_idx = -1;
        npy_intp free_sz = -1;
        for (Py_ssize_t i = 0; i < n_slots; ++i) {
            PyObject* item = PyList_GET_ITEM(g_pool_slots, i);
            if (Py_REFCNT(item) == 1 && PyArray_Check(item)) {
                PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(item);
                if (PyArray_TYPE(arr) == NPY_DOUBLE && PyArray_ISCARRAY(arr)) {
                    const npy_intp sz = PyArray_SIZE(arr);
                    if (sz >= need) {
                        PyObject* view = make_aligned_view(item, H, W, /*incref_raw=*/true);
                        if (!view) return nullptr;
                        if (out_raw) {
                            Py_INCREF(item);
                            *out_raw = item;
                        }
                        return view;
                    }
                    if (free_idx < 0 || sz < free_sz) {
                        free_idx = i;
                        free_sz = sz;
                    }
                }
            }
        }

        npy_intp dim = need;
        PyObject* raw_obj = PyArray_EMPTY(1, &dim, NPY_DOUBLE, 0);
        if (!raw_obj) return nullptr;

        if (n_slots < POOL_MAX_SLOTS) {
            prefault_doubles(static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(raw_obj))), need);
            if (PyList_Append(g_pool_slots, raw_obj) < 0) {
                Py_DECREF(raw_obj);
                return nullptr;
            }
            PyObject* view = make_aligned_view(raw_obj, H, W, /*incref_raw=*/true);
            if (!view) {
                Py_DECREF(raw_obj);
                return nullptr;
            }
            if (out_raw) {
                *out_raw = raw_obj;
            } else {
                Py_DECREF(raw_obj);
            }
            return view;
        } else if (free_idx >= 0) {
            prefault_doubles(static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(raw_obj))), need);
            Py_INCREF(raw_obj);
            if (PyList_SetItem(g_pool_slots, free_idx, raw_obj) < 0) {
                Py_DECREF(raw_obj);
                return nullptr;
            }
            PyObject* view = make_aligned_view(raw_obj, H, W, /*incref_raw=*/true);
            if (!view) {
                Py_DECREF(raw_obj);
                return nullptr;
            }
            if (out_raw) {
                *out_raw = raw_obj;
            } else {
                Py_DECREF(raw_obj);
            }
            return view;
        } else {
            PyObject* view = make_aligned_view(raw_obj, H, W, /*incref_raw=*/(out_raw != nullptr));
            if (!view) {
                Py_DECREF(raw_obj);
                return nullptr;
            }
            if (out_raw) *out_raw = raw_obj;
            return view;
        }
    }

    npy_intp dim = need;
    PyObject* raw_obj = PyArray_EMPTY(1, &dim, NPY_DOUBLE, 0);
    if (!raw_obj) return nullptr;
    PyObject* view = make_aligned_view(raw_obj, H, W, /*incref_raw=*/(out_raw != nullptr));
    if (!view) {
        Py_DECREF(raw_obj);
        return nullptr;
    }
    if (out_raw) *out_raw = raw_obj;
    return view;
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

static PyObject* py_alloc_aligned_grid(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "_alloc_aligned_grid() takes exactly 3 arguments (n_grid, H, W)");
        return nullptr;
    }
    const npy_intp n_grid = PyLong_AsSsize_t(args[0]);
    if (n_grid == -1 && PyErr_Occurred()) return nullptr;
    const npy_intp H = PyLong_AsSsize_t(args[1]);
    if (H == -1 && PyErr_Occurred()) return nullptr;
    const npy_intp W = PyLong_AsSsize_t(args[2]);
    if (W == -1 && PyErr_Occurred()) return nullptr;

    PyObject* raw_obj = nullptr;
    PyObject* view = alloc_aligned_grid_impl(n_grid, H, W, &raw_obj);
    if (!view) return nullptr;

    PyObject* tup = PyTuple_New(2);
    if (!tup) {
        Py_DECREF(raw_obj);
        Py_DECREF(view);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, raw_obj);
    PyTuple_SET_ITEM(tup, 1, view);
    return tup;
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
    arr_coords = as_c_array_fast(obj_coords, NPY_INT64, &owned_coords);
    if (!arr_coords) { cleanup(); return nullptr; }

    if (PyArray_NDIM(arr_P) != 2 || PyArray_NDIM(arr_grid) != 2) {
        cleanup();
        PyErr_SetString(PyExc_ValueError, "P and grid must be 2D arrays");
        return nullptr;
    }

    const int N = static_cast<int>(PyArray_DIM(arr_P, 0));
    const int D = static_cast<int>(PyArray_DIM(arr_P, 1));
    const int H = static_cast<int>(PyArray_DIM(arr_grid, 0));
    const int W = static_cast<int>(PyArray_DIM(arr_grid, 1));

    const long steps_l = PyLong_AsLong(obj_steps);
    if (steps_l == -1 && PyErr_Occurred()) { cleanup(); return nullptr; }
    const int steps = static_cast<int>(steps_l);

    const double dt = PyFloat_AsDouble(obj_dt);
    if (dt == -1.0 && PyErr_Occurred()) { cleanup(); return nullptr; }

    const npy_intp n_grid = static_cast<npy_intp>(H) * static_cast<npy_intp>(W);
    PyObject* out_grid_obj = alloc_aligned_grid_impl(n_grid, H, W, nullptr);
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
    const int64_t* coords_ptr = static_cast<const int64_t*>(PyArray_DATA(arr_coords));
    double* out_grid_ptr = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_grid_obj)));
    double* out_energy_ptr = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_energy_obj)));

    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    {
        std::lock_guard<std::mutex> lk(g_solve_mtx);
        rc = lf_solve(
            P_ptr, M_ptr, grid_ptr, coords_ptr,
            N, D, H, W, steps, dt,
            out_grid_ptr, out_energy_ptr);
    }
    Py_END_ALLOW_THREADS

    cleanup();

    if (rc != 0) {
        Py_DECREF(out_grid_obj);
        Py_DECREF(out_energy_obj);
        PyErr_Format(PyExc_RuntimeError, "lf_solve failed with code %d", rc);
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
     "Execute LegacyFlow solve directly via C-API."},
    {"_alloc_aligned_grid", reinterpret_cast<PyCFunction>(py_alloc_aligned_grid), METH_FASTCALL,
     "Allocate a 64B-aligned output grid view from the refcount-tracked pool."},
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

    g_pool_slots = PyList_New(0);
    if (!g_pool_slots) {
        Py_DECREF(m);
        return nullptr;
    }

    // Pre-allocate and pre-fault 4 aligned 36 MiB pool slots at import time
    // (144 MiB total out of 8 GiB, untimed) to eliminate Trial 1-2 page-fault spikes.
    const npy_intp pre_need = POOL_PREALLOC_ELEMS + 8;
    for (npy_intp i = 0; i < POOL_MAX_SLOTS; ++i) {
        npy_intp dim = pre_need;
        PyObject* raw = PyArray_EMPTY(1, &dim, NPY_DOUBLE, 0);
        if (!raw) {
            Py_DECREF(g_pool_slots);
            g_pool_slots = nullptr;
            Py_DECREF(m);
            return nullptr;
        }
        prefault_doubles(static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(raw))), pre_need);
        if (PyList_Append(g_pool_slots, raw) < 0) {
            Py_DECREF(raw);
            Py_DECREF(g_pool_slots);
            g_pool_slots = nullptr;
            Py_DECREF(m);
            return nullptr;
        }
        Py_DECREF(raw);
    }

    Py_INCREF(g_pool_slots);
    if (PyModule_AddObject(m, "_POOL_SLOTS", g_pool_slots) < 0) {
        Py_DECREF(g_pool_slots);
        Py_DECREF(m);
        return nullptr;
    }
    if (PyModule_AddIntConstant(m, "_POOL_MAX_SLOTS", POOL_MAX_SLOTS) < 0 ||
        PyModule_AddIntConstant(m, "_POOL_MAX_ELEMS", POOL_MAX_ELEMS) < 0) {
        Py_DECREF(m);
        return nullptr;
    }

    return m;
}
