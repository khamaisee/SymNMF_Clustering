#ifndef SYMNMF_H
#define SYMNMF_H

#define EPSILON 1e-4
#define MAX_ITER 300
#define BETA 0.5

double** malloc_matrix(int dim_0, int dim_1);
void free_matrix(double **mat, int n);
void get_dimensions(FILE *file, int *n, int *d);
int read_points(FILE *file, double **data, int *n, int d);
double** parse_data(char *file_name, int *n, int *d);
double dist(double *x, double *y, int d);
double** sym(double **data, int n, int d);
double* ddg_arr(double **A, int n);
double** ddg(double **data, int n, int d);
double** norm(double **data, int n, int d);
double** tran_matrix(double **mat, int n, int m);
double** mul_matrix(double **A, double **B, int n, int l, int m);
double frobenius_norm(double **A, double **B, int n, int m);
double** symnmf(double **H, double **W, int n, int k);
void print_matrix(double **mat, int n, int m);
void print_arr_as_matrix(double *arr, int n);

#endif