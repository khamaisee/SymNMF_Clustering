#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "symnmf.h" 

/* Allocates memory for a 2D array of doubles and handles cleanup on failure. */
double** malloc_matrix(int dim_0, int dim_1){
    double **mat;
    int i, j;

    mat = (double**) malloc(dim_0 * sizeof(double*));
    if (!mat) return NULL;

    for(i = 0; i < dim_0; i++){
        mat[i] = (double*) calloc(dim_1, sizeof(double));
        if (!mat[i]){
            for(j = 0; j < i; j++){
                free(mat[j]);
            }
            free(mat);
            return NULL;
        }
    }
    return mat;
}

/* Frees the memory allocated for a 2D matrix. */
void free_matrix(double **mat, int n){
    int i;
    for(i = 0; i < n; i++) free(mat[i]);
    free(mat);
}

/* Helper: Extracts dimension and point count from the file. */
void get_dimensions(FILE *file, int *n, int *d) {
    char line[2048];
    int i = 0;
    *d = 1;
    *n = 1;
    fgets(line, sizeof(line), file);
    while(i < 2048 && line[i] != '\0') {
        if(line[i] == ',') (*d)++;
        i++;
    }
    while(fgets(line, sizeof(line), file) != NULL) (*n)++;
    rewind(file);
}

/* Helper: Reads coordinates from the file into the data matrix safely. */
int read_points(FILE *file, double **data, int *n, int d) {
    int i = 0, j;
    char line[2048], *ptr, *end;
    while(fgets(line, sizeof(line), file) != NULL) {
        j = 0; 
        ptr = line;
        if(*ptr == '\n' || *ptr == '\0') continue;
        while(*ptr != '\0' && *ptr != '\n') {
            if(j >= d) return 0; /* Too many dimensions */
            data[i][j] = strtod(ptr, &end);
            if(ptr == end) break;
            j++;
            if(*end == ',') ptr = end + 1;
            else break;
        }
        if(j < d) return 0; /* Too few dimensions */
        i++;
    }
    *n = i; /* Update to actual parsed lines */
    return 1;
}

/* Parses the input file and returns a populated data matrix. */
double** parse_data(char *file_name, int *n, int *d) {
    FILE *file = fopen(file_name, "r");
    double **data;
    if (!file) return NULL;
    
    fseek(file, 0, SEEK_END);
    if (ftell(file) == 0) { fclose(file); return NULL; }
    rewind(file);

    get_dimensions(file, n, d);
    
    data = malloc_matrix(*n, *d);
    if (!data) { fclose(file); return NULL; }
    
    if (!read_points(file, data, n, *d)) {
        fclose(file);
        free_matrix(data, *n);
        return NULL;
    }
    
    fclose(file);
    return data;
}

/* Calculates the squared Euclidean distance exponential between two points. */
double dist(double *x, double *y, int d){
    int i;
    double sum = 0, sub = 0;
    for(i = 0; i < d; i++){
        sub = x[i] - y[i];
        sum -= sub * sub;
    }
    return exp(sum * 0.5);
}

/* Computes the Similarity Matrix from the data points. */
double** sym(double **data, int n, int d){
    int i, j;
    double **A = malloc_matrix(n, n);
    if(!A) return NULL;
    for(i = 0; i < n; i++){
        for(j = i+1; j < n; j++){
            A[i][j] = dist(data[i], data[j], d);
            A[j][i] = A[i][j];
        }
        A[i][i] = 0;
    }
    return A;
}

/* Computes the array representation of the Diagonal Degree Matrix. */
double* ddg_arr(double **A, int n){
    int i, j;
    double *D = (double*) calloc(n, sizeof(double));
    if(!D) return NULL;
    for(i = 0; i < n; i++)
        for(j = 0; j < n; j++)
            D[i] += A[i][j];
    return D;
}

/* Computes the full Diagonal Degree Matrix for output. */
double** ddg(double **data, int n, int d){
    int i, j;
    double **A, *D, **D_mat;
    A = sym(data, n, d);
    if(!A) return NULL;
    D = ddg_arr(A, n);
    free_matrix(A, n);
    if(!D) return NULL;
    D_mat = malloc_matrix(n, n);
    if(!D_mat){ free(D); return NULL; }
    for(i = 0; i < n; i++)
        for(j = 0; j < n; j++)  
            D_mat[i][j] = (i == j) ? D[i] : 0.0000;
    free(D);
    return D_mat;
}

/* Computes the Normalized Similarity Matrix (W). */
double** norm(double **data, int n, int d){
    int i, j;
    double **A, *D, **W;
    A = sym(data, n, d);
    if(!A) return NULL;
    D = ddg_arr(A, n);
    if(!D){ free_matrix(A, n); return NULL; }
    W = A; /* Reusing A's memory for W */
    for(i = 0; i < n; i++) {
        if (D[i] <= 0.0) { free(D); free_matrix(W, n); return NULL; }
        D[i] = 1.0 / sqrt(D[i]);
    }
    for(i = 0; i < n; i++)
        for(j = 0; j < n; j++)
            W[i][j] = A[i][j] * D[i] * D[j];
    free(D);
    return W;
}

/* Transposes a matrix. */
double** tran_matrix(double **mat, int n, int m){
    double **res = malloc_matrix(m, n);
    int i, j;
    if(!res) return NULL;
    for(i = 0; i < m; i++)
        for(j = 0; j < n; j++)
            res[i][j] = mat[j][i];
    return res;
}

/* Multiplies two matrices A(nxl) and B(lxm) to create result(nxm). */
double** mul_matrix(double **A, double **B, int n, int l, int m){
    double **res = malloc_matrix(n, m);
    int i, j, p;
    if(!res) return NULL;
    for(i = 0; i < n; i++)
        for(j = 0; j < m; j++)
            for(p = 0; p < l; p++)
                res[i][j] += A[i][p] * B[p][j];
    return res;
}

/* Calculates the Frobenius norm of the difference between two matrices. */
double frobenius_norm(double **A, double **B, int n, int m){
    int i, j;
    double res = 0.0, diff;
    for(i = 0; i < n; i++)
        for(j = 0; j < m; j++){
            diff = A[i][j] - B[i][j];
            res += diff * diff;
        }
    return res;
}

/* Performs symmetric non-negative matrix factorization optimization. */
double** symnmf(double **H, double **W, int n, int k){
    int t, i, j;
    double **nxt_H, **H_T, **A, **B, **tmp;
    nxt_H = malloc_matrix(n, k);
    if(!nxt_H) return NULL;

    for(t = 0; t < MAX_ITER; t++){
        H_T = tran_matrix(H, n, k);
        if(!H_T){ free_matrix(nxt_H, n); return NULL; }
        
        tmp = mul_matrix(H, H_T, n, k, n);
        free_matrix(H_T, k);
        if(!tmp){ free_matrix(nxt_H, n); return NULL; }
        
        B = mul_matrix(tmp, H, n, n, k);
        free_matrix(tmp, n);
        if(!B){ free_matrix(nxt_H, n); return NULL; }
        
        A = mul_matrix(W, H, n, n, k);
        if(!A){ free_matrix(B, n); free_matrix(nxt_H, n); return NULL; }
        
        for(i = 0; i < n; i++)
            for(j = 0; j < k; j++)
                nxt_H[i][j] = H[i][j] * ((1 - BETA) + BETA * A[i][j] / B[i][j]);

        free_matrix(A, n); free_matrix(B, n);

        if(frobenius_norm(nxt_H, H, n, k) < EPSILON) break;

        for(i = 0; i < n; i++)
            for(j = 0; j < k; j++)
                H[i][j] = nxt_H[i][j];
    }
    return nxt_H;
}

/* Prints a 2D matrix formatted to 4 decimal places. */
void print_matrix(double **mat, int n, int m){
    int i, j;
    for(i = 0; i < n; i++){
        for(j = 0; j < m; j++){
            if(j > 0) printf(",");
            printf("%.4f", mat[i][j]);
        }
        printf("\n");
    }
}

/* Prints a 1D array formatted as a diagonal matrix. */
void print_arr_as_matrix(double *arr, int n){
    int i, j;
    for(i = 0; i < n; i++){
        for(j = 0; j < n; j++){
            if(j > 0) printf(",");
            if(j == i) printf("%.4f", arr[i]);
            else printf("0.0000");
        }
        printf("\n");
    }
}

/* Main driver function for standalone C execution. */
int main(int argc, char *argv[]) {
    int n, d;
    char *goal, *file_name;
    double **data, **result;

    if (argc != 3){
        printf("An Error Has Occurred\n");
        return 1;
    }

    goal = argv[1];
    file_name = argv[2];

    if (strcmp(goal, "sym") != 0 && strcmp(goal, "ddg") != 0 && strcmp(goal, "norm") != 0){
        printf("An Error Has Occurred\n");
        return 1;
    }

    data = parse_data(file_name, &n, &d);
    if(!data){ printf("An Error Has Occurred\n"); return 1; }

    if(strcmp(goal, "sym") == 0) result = sym(data, n, d);
    else if(strcmp(goal, "ddg") == 0) result = ddg(data, n, d);
    else result = norm(data, n, d);

    free_matrix(data, n);
    if(!result){ printf("An Error Has Occurred\n"); return 1; }
    
    print_matrix(result, n, n);
    free_matrix(result, n);
    return 0;
}