#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <math.h>
#include "symnmf.h"

/* Converts Python list of lists to C double** */
static double** pylist_to_matrix(PyObject *py_mat, int n, int m) {
    int i, j;
    double **mat = malloc_matrix(n, m);
    if (!mat) return NULL;
    for (i = 0; i < n; i++) {
        PyObject *row = PyList_GetItem(py_mat, i);
        for (j = 0; j < m; j++) {
            mat[i][j] = PyFloat_AsDouble(PyList_GetItem(row, j));
        }
    }
    return mat;
}

/* Converts C double** back to Python list of lists */
static PyObject* matrix_to_pylist(double **mat, int n, int m) {
    int i, j;
    PyObject *result = PyList_New(n);
    if (!result) return NULL;
    for (i = 0; i < n; i++) {
        PyObject *row = PyList_New(m);
        if (!row) { Py_DECREF(result); return NULL; }
        for (j = 0; j < m; j++) {
            PyObject *val = PyFloat_FromDouble(mat[i][j]);
            if (!val) { Py_DECREF(row); Py_DECREF(result); return NULL; }
            PyList_SET_ITEM(row, j, val); /* steals ref, no error check needed */
        }
        PyList_SET_ITEM(result, i, row);
    }
    return result;
}

/* Helper: Validates and extracts a 2D matrix from Python arguments */
static double** extract_data_matrix(PyObject *args, int *n, int *d) {
    PyObject *py_data, *first;
    
    if (!PyArg_ParseTuple(args, "O", &py_data) || !PyList_Check(py_data)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }
    
    *n = (int)PyList_Size(py_data);
    first = PyList_GetItem(py_data, 0);
    
    if (!PyList_Check(first)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }
    
    *d = (int)PyList_Size(first);
    return pylist_to_matrix(py_data, *n, *d);
}

/* Wrapper for sym: Computes the Similarity Matrix */
static PyObject* py_sym(PyObject *self, PyObject *args) {
    int n, d;
    double **data, **A;
    PyObject *result;
    
    data = extract_data_matrix(args, &n, &d);
    if (!data) return NULL;
    
    A = sym(data, n, d);
    free_matrix(data, n);
    if (!A) return NULL;
    
    result = matrix_to_pylist(A, n, n);
    free_matrix(A, n);
    return result;
}

/* Wrapper for ddg: Computes the Diagonal Degree Matrix */
static PyObject* py_ddg(PyObject *self, PyObject *args) {
    int n, d;
    double **data, **D;
    PyObject *result;
    
    data = extract_data_matrix(args, &n, &d);
    if (!data) return NULL;
    
    D = ddg(data, n, d);
    free_matrix(data, n);
    if (!D) return NULL;
    
    result = matrix_to_pylist(D, n, n);
    free_matrix(D, n);
    return result;
}

/* Wrapper for norm: Computes the Normalized Similarity Matrix */
static PyObject* py_norm(PyObject *self, PyObject *args) {
    int n, d;
    double **data, **W;
    PyObject *result;
    
    data = extract_data_matrix(args, &n, &d);
    if (!data) return NULL;
    
    W = norm(data, n, d);
    free_matrix(data, n);
    if (!W) return NULL;
    
    result = matrix_to_pylist(W, n, n);
    free_matrix(W, n);
    return result;
}

/* Validates input arguments for the symnmf wrapper, extracting n and k. */
static int validate_symnmf_args(PyObject *py_H, PyObject *py_W, int *n, int *k) {
    PyObject *first_point;
    
    if (!PyList_Check(py_H) || !PyList_Check(py_W)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return 0;
    }
    *n = (int)PyList_Size(py_H);
    first_point = PyList_GetItem(py_H, 0);
    if (!PyList_Check(first_point)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return 0;
    }
    *k = (int)PyList_Size(first_point);
    first_point = PyList_GetItem(py_W, 0);
    if (!PyList_Check(first_point) || (int)PyList_Size(first_point) != *n) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return 0;
    }
    return 1;
}

/* Wrapper for symnmf: Performs the optimization. */
static PyObject* py_symnmf(PyObject *self, PyObject *args) {
    PyObject *py_H, *py_W, *result;
    int n, k;
    double **W, **H, **result_H;
    
    if (!PyArg_ParseTuple(args, "OO", &py_H, &py_W)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }
    if (!validate_symnmf_args(py_H, py_W, &n, &k)) return NULL;
    
    H = pylist_to_matrix(py_H, n, k);
    if (!H) return NULL;
    W = pylist_to_matrix(py_W, n, n);
    if (!W) { free_matrix(H, n); return NULL; }
    
    result_H = symnmf(H, W, n, k);
    free_matrix(H, n); 
    free_matrix(W, n);
    
    if (!result_H) return NULL;
    result = matrix_to_pylist(result_H, n, k);
    free_matrix(result_H, n);
    return result;
}

/* Method declarations for the Python module */
static PyMethodDef symnmf_methods[] = {
    {"sym",    py_sym,    METH_VARARGS, "Compute similarity matrix"},
    {"ddg",    py_ddg,    METH_VARARGS, "Compute diagonal degree matrix"},
    {"norm",   py_norm,   METH_VARARGS, "Compute normalized similarity matrix"},
    {"symnmf", py_symnmf, METH_VARARGS, "Compute symNMF"},
    {NULL, NULL, 0, NULL}
};

/* Module definition */
static struct PyModuleDef symnmf_module = {
    PyModuleDef_HEAD_INIT, "symnmfmodule", NULL, -1, symnmf_methods
};

/* Module initialization function */
PyMODINIT_FUNC PyInit_symnmfmodule(void) {
    return PyModule_Create(&symnmf_module);
}