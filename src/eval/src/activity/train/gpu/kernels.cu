static constexpr int dense = 2 * W + 2 * W * H + 2 * H + 3;
// Matches Rust Item. Feature offsets are relative to one model.
struct Item {
    unsigned int offset;
    unsigned short us, them;
    short mat, cap;
    float target, weight, slope, scale;
};
static_assert(sizeof(Item) == 28);
__device__ inline float bounded(float x) {
    return fmaxf(-4095.f / INPUT_SCALE, fminf(4095.f / INPUT_SCALE, x));
}
__device__ inline float activate(float x) {
    // Match the engine's rounded input and integer square, including negative inputs.
    float v = floorf(INPUT_SCALE * fmaxf(-1.f, fminf(1.f, x)) + .5f);
    return floorf(v * v * (512.f / (INPUT_SCALE * INPUT_SCALE)) + .5f) / 512.f;
}
__device__ inline float derivative(float x, float activation) {
    return activation < 1.f ? copysignf(2.f * sqrtf(activation), x) : 0.f;
}
__device__ inline float logistic(float x) { return 1.f / (1.f + __expf(-x)); }
extern "C" __global__ void project(const unsigned short *idx, const Item *data,
                                   const float *weights, float *sums, float *inputs, int count,
                                   int rows) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = t / W, x = t % W, y = x ^ (W / 2);
    if (i >= count)
        return;
    Item r = data[i];
    const unsigned short *u = idx + r.offset;
    float a = 0, b = 0;
#pragma unroll 4
    for (int j = 0; j < r.us; j++)
        a += weights[(int)u[j] * W + x];
    u += r.us;
#pragma unroll 4
    for (int j = 0; j < r.them; j++)
        b += weights[(int)u[j] * W + y];
    const float *bias = weights + rows * W;
    const float *cross = bias + W;
    int ax = i * W * 2 + x, by = i * W * 2 + W + y;
    sums[ax] = a;
    sums[by] = b;
    inputs[ax] = activate(a + bounded(b) * cross[x] + bias[x]);
    inputs[by] = activate(b + bounded(a) * cross[y] + bias[y]);
}
extern "C" __global__ void loss(const Item *data, const float *weights, const float *hidden,
                                float *readout_grad, float *dh, int count, int rows, float limit,
                                float *scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Item r = data[i];
    const float *hb = weights + (rows + 2) * W + 2 * W * H;
    const float *o = hb + H;
    const float *base = o + H;
    float val = base[0] + base[1] * r.mat + base[2] * r.cap;
    float act[H];
#pragma unroll
    for (int j = 0; j < H; j++) {
        float x = hidden[i * H + j] + hb[j];
        act[j] = fmaxf(x, HIDDEN_SLOPE * x);
        val += act[j] * o[j];
    }
    // Use the engine score for the loss and pass its gradient straight through.
    val += fmaxf(-CENTER_LIMIT, fminf(CENTER_LIMIT, CENTER_GAIN * val));
    float z = roundf(val * 300.f) * (r.scale / 300.f);
    float zc = fminf(limit, fmaxf(-limit, z));
    float q = r.target * .01f;
    float w = logistic(r.slope * (zc - 1.f)), l = logistic(r.slope * (-zc - 1.f)),
          tw = logistic(r.slope * (q - 1.f)), tl = logistic(r.slope * (-q - 1.f));
    float d = r.slope * ((w - tw) * (1.f - tl) - (l - tl) * (1.f - tw));
    if (scores)
        scores[i] = val;
    d *= r.scale * r.weight;
#pragma unroll
    for (int j = 0; j < H; j++) {
        dh[i * H + j] = d * o[j] * (act[j] > 0.f ? 1.f : HIDDEN_SLOPE);
        readout_grad[i * (H + 3) + j] = d * act[j];
    }
    readout_grad[i * (H + 3) + H] = d;
    readout_grad[i * (H + 3) + H + 1] = d * r.mat;
    readout_grad[i * (H + 3) + H + 2] = d * r.cap;
}
extern "C" __global__ void backward(const unsigned short *idx, const Item *data,
                                    const float *weights, const float *sums, const float *inputs,
                                    const float *input_grad, float *g, float *proj_grad, int count,
                                    int rows) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = t / W, x = t % W, y = x ^ (W / 2);
    if (i >= count)
        return;
    Item r = data[i];
    const unsigned short *u = idx + r.offset;
    const float *cross = weights + (rows + 1) * W;
    int ax = i * W * 2 + x, by = i * W * 2 + W + y;
    int bx = i * W * 2 + W + x, ay = i * W * 2 + y;
    const float *bias = weights + rows * W;
    float a = bounded(sums[ax]), b = bounded(sums[by]), c = bounded(sums[ay]);
    float da = input_grad[ax] * derivative(sums[ax] + b * cross[x] + bias[x], inputs[ax]);
    float db = input_grad[by] * derivative(sums[by] + a * cross[y] + bias[y], inputs[by]);
    float dc = input_grad[bx] * derivative(sums[bx] + c * cross[x] + bias[x], inputs[bx]);
    proj_grad[ax] = da + dc;
    proj_grad[bx] = da * b + dc * c;
    float dx = da + (a == sums[ax] ? db * cross[y] : 0.f);
    float dy = db + (b == sums[by] ? da * cross[x] : 0.f);
#pragma unroll 4
    for (int j = 0; j < r.us; j++)
        atomicAdd(g + (int)u[j] * W + x, dx);
    u += r.us;
#pragma unroll 4
    for (int j = 0; j < r.them; j++)
        atomicAdd(g + (int)u[j] * W + y, dy);
}

// Each block reduces one column of the bias, cross or output gradients.
extern "C" __global__ void reduce(const float *proj, const float *dh, const float *head, float *g,
                                  int n, int rows) {
    int col = blockIdx.x;
    int stride = 2 * W;
    const float *src = proj;
    int dst = rows * W + col;
    if (col >= 2 * W) {
        dst += 2 * W * H;
        col -= 2 * W;
        src = dh;
        stride = H;
        if (col >= H) {
            col -= H;
            src = head;
            stride = H + 3;
        }
    }
    __shared__ float partial[128];
    int t = threadIdx.x;
    float sum = 0;
    for (int i = t; i < n; i += 128)
        sum += src[i * stride + col];
    partial[t] = sum;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (t < step)
            partial[t] += partial[t + step];
        __syncthreads();
    }
    if (t == 0)
        g[dst] = partial[0];
}

// Clamp the floating point table itself. Only round the inference copy.
__device__ inline void quantize(float &w, float &out, int i, int table) {
    if (i < table) {
        w = fmaxf(-128.f / INPUT_SCALE, fminf(127.f / INPUT_SCALE, w));
        out = rintf(w * INPUT_SCALE) / INPUT_SCALE;
    } else if (i < table + 2 * W + 2 * W * H) {
        float scale = i < table + W ? INPUT_SCALE : 4096.f;
        out = fmaxf(-32768.f, fminf(32767.f, rintf(w * scale))) / scale;
    } else
        out = w;
}

extern "C" __global__ void bound(float *w, float *out, int table) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < table + dense)
        quantize(w[i], out[i], i, table);
}

extern "C" __global__ void update(float *w, float *out, float *grad, float *m, float *v, int table,
                                  float alpha, float eps, float inv_batch, float beta1, float beta2,
                                  float dense_multiplier, float table_decay) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= table + dense)
        return;
    float d = grad[i] * inv_batch;
    grad[i] = 0;
    float s = m[i] = m[i] * beta1 + (1.f - beta1) * d;
    float q = v[i] = v[i] * beta2 + (1.f - beta2) * d * d;
    float rate = i < table ? alpha : alpha * dense_multiplier;
    if (i < table)
        w[i] *= 1.f - alpha * table_decay;
    w[i] -= rate * s / (__fsqrt_rn(q) + (i < table ? eps : 1e-8f));
    quantize(w[i], out[i], i, table);
}
extern "C" __global__ void average(float *avg, const float *w, int n, float decay) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        avg[i] = decay * avg[i] + (1.f - decay) * w[i];
}
