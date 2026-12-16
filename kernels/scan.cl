kernel void block_reduce(global const float *in, global float *out, int n) {
    local float sums[WG];
    int lane = get_local_id(0), i = 2 * WG * get_group_id(0) + lane;
    sums[lane] = (i < n ? in[i] : 0) + (i+WG < n ? in[i+WG] : 0);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = WG/2; d; d /= 2) {
        if (lane < d) sums[lane] += sums[lane+d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[get_group_id(0)] = sums[0];
}

// Blelloch exclusive tree; adding the original value gives inclusive sums.
// Instantiate the same algorithm for data values and integer filter offsets.
#define SCAN_KERNELS(TYPE, SCAN, ADD) \
kernel void SCAN(global const TYPE *in, global TYPE *out, global TYPE *totals, int n) { \
    local TYPE tree[2*WG]; \
    int t = get_local_id(0), base = get_group_id(0)*2*WG, i = base+t; \
    TYPE a = i < n ? in[i] : 0, b = i+WG < n ? in[i+WG] : 0; \
    tree[t] = a; tree[t+WG] = b; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int d=1; d<2*WG; d*=2) { \
        int k=(t+1)*2*d-1; \
        if (k < 2*WG) tree[k] += tree[k-d]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (t == 0) { totals[get_group_id(0)] = tree[2*WG-1]; tree[2*WG-1]=0; } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int d=WG; d; d/=2) { \
        int k=(t+1)*2*d-1; \
        if (k < 2*WG) { TYPE tmp=tree[k-d]; tree[k-d]=tree[k]; tree[k]+=tmp; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (i < n) out[i]=tree[t]+a; \
    if (i+WG < n) out[i+WG]=tree[t+WG]+b; \
} \
kernel void ADD(global TYPE *out, global const TYPE *totals, int n) { \
    int i=get_global_id(0), block=i/(2*WG); \
    if (i<n && block>0) out[i] += totals[block-1]; \
}

SCAN_KERNELS(float, scan_float, add_float)
SCAN_KERNELS(uint, scan_uint, add_uint)

kernel void mark_positive(global const float *in, global uint *marks, int n) {
    int i=get_global_id(0);
    if (i<n) marks[i]=in[i]>0;
}
kernel void scatter_positive(global const float *in, global const uint *offsets,
                             global float *out, int n) {
    int i=get_global_id(0);
    if (i<n && in[i]>0) out[offsets[i]-1]=in[i];
}
