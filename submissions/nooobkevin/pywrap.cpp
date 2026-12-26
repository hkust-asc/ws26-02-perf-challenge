#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <dlfcn.h>
#include <cstdint>

typedef uint64_t (*AcquireFn)(size_t, double**);
typedef void (*ReleaseFn)(uint64_t);
typedef int (*SolveFn)(
    const double*, const double*, const double*, const long*,
    int, int, int, int, int, double, double*, double*);

static void* g_so = nullptr;
static AcquireFn g_acq = nullptr;
static ReleaseFn g_rel = nullptr;
static SolveFn g_attn = nullptr;
static SolveFn g_hot = nullptr;
static SolveFn g_diff = nullptr;
static bool g_alive = true;

static void capsule_release(PyObject* cap) {
    if (!g_alive || !g_rel) return;
    void* p = PyCapsule_GetPointer(cap, "lf_out");
    if (p) g_rel(reinterpret_cast<uint64_t>(p));
}

static void on_exit_cleanup() {
    g_alive = false;
}

static PyObject* make_pinned_array(npy_intp ndim, npy_intp* dims, size_t cells, double** out_ptr) {
    uint64_t h = g_acq(cells * sizeof(double), out_ptr);
    if (!h || !*out_ptr) return nullptr;
    PyObject* cap = PyCapsule_New(reinterpret_cast<void*>(h), "lf_out", capsule_release);
    if (!cap) {
        g_rel(h);
        *out_ptr = nullptr;
        return nullptr;
    }
    PyArray_Descr* descr = PyArray_DescrFromType(NPY_DOUBLE);
    PyObject* arr = PyArray_NewFromDescr(
        &PyArray_Type, descr, static_cast<int>(ndim), dims,
        nullptr, *out_ptr, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_WRITEABLE | NPY_ARRAY_ALIGNED,
        nullptr);
    if (!arr) {
        Py_DECREF(cap);
        *out_ptr = nullptr;
        return nullptr;
    }
    if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(arr), cap) < 0) {
        Py_DECREF(cap);
        Py_DECREF(arr);
        *out_ptr = nullptr;
        return nullptr;
    }
    return arr;
}

static PyObject* py_init(PyObject*, PyObject* args) {
    const char* path = nullptr;
    if (!PyArg_ParseTuple(args, "s", &path)) return nullptr;
    if (g_so) Py_RETURN_TRUE;
    g_so = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!g_so) {
        PyErr_SetString(PyExc_RuntimeError, dlerror());
        return nullptr;
    }
    g_acq = reinterpret_cast<AcquireFn>(dlsym(g_so, "lf_acquire_output"));
    g_rel = reinterpret_cast<ReleaseFn>(dlsym(g_so, "lf_release_output"));
    g_attn = reinterpret_cast<SolveFn>(dlsym(g_so, "lf_solve_attn_fast"));
    g_hot = reinterpret_cast<SolveFn>(dlsym(g_so, "lf_solve_hot_fast"));
    g_diff = reinterpret_cast<SolveFn>(dlsym(g_so, "lf_solve_diff_fast"));
    if (!g_acq || !g_rel || !g_attn || !g_hot || !g_diff) {
        PyErr_SetString(PyExc_RuntimeError, "missing legacyflow symbols");
        return nullptr;
    }
    Py_AtExit(on_exit_cleanup);
    Py_RETURN_TRUE;
}

static PyObject* py_solve_fast(PyObject*, PyObject* args) {
    if (!g_acq || PyTuple_GET_SIZE(args) != 6) Py_RETURN_NONE;
    PyObject* oP = PyTuple_GET_ITEM(args, 0);
    PyObject* oM = PyTuple_GET_ITEM(args, 1);
    PyObject* oG = PyTuple_GET_ITEM(args, 2);
    PyObject* oC = PyTuple_GET_ITEM(args, 3);
    if (!PyArray_CheckExact(oP) || !PyArray_CheckExact(oM) ||
        !PyArray_CheckExact(oG) || !PyArray_CheckExact(oC)) Py_RETURN_NONE;

    auto* aP = reinterpret_cast<PyArrayObject*>(oP);
    auto* aM = reinterpret_cast<PyArrayObject*>(oM);
    auto* aG = reinterpret_cast<PyArrayObject*>(oG);
    auto* aC = reinterpret_cast<PyArrayObject*>(oC);
    if (PyArray_NDIM(aP) != 2 || PyArray_NDIM(aM) != 2 ||
        PyArray_NDIM(aG) != 2 || PyArray_NDIM(aC) != 2) Py_RETURN_NONE;
    if (PyArray_TYPE(aP) != NPY_DOUBLE || PyArray_TYPE(aM) != NPY_DOUBLE ||
        PyArray_TYPE(aG) != NPY_DOUBLE || PyArray_TYPE(aC) != NPY_INT64) Py_RETURN_NONE;
    if (!PyArray_IS_C_CONTIGUOUS(aP) || !PyArray_IS_C_CONTIGUOUS(aM) ||
        !PyArray_IS_C_CONTIGUOUS(aG) || !PyArray_IS_C_CONTIGUOUS(aC)) Py_RETURN_NONE;

    PyObject* oSteps = PyTuple_GET_ITEM(args, 4);
    PyObject* oDt = PyTuple_GET_ITEM(args, 5);
    long s_val = PyLong_AsLong(oSteps);
    if (s_val == -1 && PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
    int steps = static_cast<int>(s_val);
    double dt = PyFloat_AsDouble(oDt);
    if (dt == -1.0 && PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
    if (!(dt > 0.0 && dt <= 0.25 && steps > 0 && steps * dt <= 12.0)) Py_RETURN_NONE;

    npy_intp N = PyArray_DIM(aP, 0), D = PyArray_DIM(aP, 1);
    npy_intp H = PyArray_DIM(aG, 0), W = PyArray_DIM(aG, 1);
    if (PyArray_DIM(aM, 0) != D || PyArray_DIM(aM, 1) != D) Py_RETURN_NONE;
    if (PyArray_DIM(aC, 0) != N || PyArray_DIM(aC, 1) != 2) Py_RETURN_NONE;

    SolveFn fn = nullptr;
    if (3072 <= N && N <= 12288 && (D == 64 || D == 96 || D == 128) &&
        steps % 5 == 0 && H * W <= (1L << 20) && W >= 128 && H >= 128 && H >= 2 * steps) {
        fn = g_attn;
    } else if (3072 <= N && N <= 12288 && (D == 64 || D == 96 || D == 128) &&
               steps >= 16 && steps % 16 == 0 && H * W >= (1L << 20) && W >= 128 && H >= 2 * steps + 288) {
        fn = g_hot;
    } else if (0 < N && N <= 2048 && 0 < D && D <= 128 &&
               steps >= 16 && steps % 16 == 0 && H * W >= (1L << 20) && W >= 128 && H >= 2 * steps + 288) {
        fn = g_diff;
    }
    if (!fn) Py_RETURN_NONE;

    npy_intp gdims[2] = {H, W};
    npy_intp edims[1] = {N};
    double* gp = nullptr;
    double* ep = nullptr;
    PyObject* out_g = make_pinned_array(2, gdims, static_cast<size_t>(H) * W, &gp);
    if (!out_g) Py_RETURN_NONE;
    PyObject* out_e = make_pinned_array(1, edims, static_cast<size_t>(N), &ep);
    if (!out_e) {
        Py_DECREF(out_g);
        Py_RETURN_NONE;
    }
    int st = fn(
        static_cast<const double*>(PyArray_DATA(aP)),
        static_cast<const double*>(PyArray_DATA(aM)),
        static_cast<const double*>(PyArray_DATA(aG)),
        static_cast<const long*>(PyArray_DATA(aC)),
        static_cast<int>(N), static_cast<int>(D), static_cast<int>(H), static_cast<int>(W),
        steps, dt, gp, ep);
    if (st != 0) {
        Py_DECREF(out_g);
        Py_DECREF(out_e);
        Py_RETURN_NONE;
    }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, out_g);
    PyTuple_SET_ITEM(tup, 1, out_e);
    return tup;
}

static PyMethodDef methods[] = {
    {"init", py_init, METH_VARARGS, "Bind legacyflow shared library."},
    {"solve_fast", py_solve_fast, METH_VARARGS, "Zero-overhead fast solve entry."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_lf_pywrap", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__lf_pywrap(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
