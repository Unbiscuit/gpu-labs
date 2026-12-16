#define WG 256
#define TILE 16

kernel void matrix_vector(global const float *a, global const float *x,
                          global float *out, int cols) {
    local float partial[WG];
    int row = get_group_id(0), lane = get_local_id(0);
    float sum = 0;
    for (int j = lane; j < cols; j += WG) sum += a[row * cols + j] * x[j];
    partial[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = WG / 2; d; d /= 2) {
        if (lane < d) partial[lane] += partial[lane + d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[row] = partial[0];
}

kernel void matrix_matrix(global const float *a, global const float *b,
                          global float *out, int rows, int inner, int cols) {
    local float left[TILE][TILE], right[TILE][TILE];
    int x = get_local_id(0), y = get_local_id(1);
    int col = get_global_id(0), row = get_global_id(1);
    float sum = 0;
    for (int k = 0; k < inner; k += TILE) {
        left[y][x] = row < rows && k+x < inner ? a[row*inner+k+x] : 0;
        right[y][x] = k+y < inner && col < cols ? b[(k+y)*cols+col] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < TILE; ++j) sum += left[y][j] * right[j][x];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < rows && col < cols) out[row*cols+col] = sum;
}
