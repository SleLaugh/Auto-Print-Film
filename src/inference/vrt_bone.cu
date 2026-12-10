// 在相机网格逐层采样源 CT。边界遵循 ITK 连续索引的半体素范围。
extern "C" __global__ void sample_grid(
    const float *volume, int sx, int sy, int sz, const double *matrix,
    int size, int first, int count, float *layers)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = size * size;
    if (index >= plane * count) return;

    const int column = index % size;
    const int row = index / size % size;
    const int depth = first + index / plane;
    double point[3];
    for (int axis = 0; axis < 3; ++axis) {
        const double *m = matrix + 4 * axis;
        point[axis] = m[0] * column + m[1] * row + m[2] * depth + m[3];
    }
    if (point[0] < -0.5 || point[0] >= sx - 0.5 ||
        point[1] < -0.5 || point[1] >= sy - 0.5 ||
        point[2] < -0.5 || point[2] >= sz - 0.5) {
        layers[index] = -1024;
        return;
    }

    const double x = fmin(fmax(0., point[0]), sx - 1.);
    const double y = fmin(fmax(0., point[1]), sy - 1.);
    const double z = fmin(fmax(0., point[2]), sz - 1.);
    const int ix = (int)x, iy = (int)y, iz = (int)z;
    const size_t stride = (size_t)sx * sy;
    const size_t dx = ix + 1 < sx ? 1 : 0;
    const size_t dy = iy + 1 < sy ? sx : 0;
    const size_t dz = iz + 1 < sz ? stride : 0;
    const float *v = volume + iz * stride + (size_t)iy * sx + ix;
    const double fx = x - ix, fy = y - iy, fz = z - iz;
    const double a = v[0] + fx * ((double)v[dx] - v[0]);
    const double b = v[dy] + fx * ((double)v[dy + dx] - v[dy]);
    const double c = v[dz] + fx * ((double)v[dz + dx] - v[dz]);
    const double d = v[dz + dy] + fx * ((double)v[dz + dy + dx] - v[dz + dy]);
    const double near_value = a + fy * (b - a);
    const double far_value = c + fy * (d - c);
    layers[index] = (float)(near_value + fz * (far_value - near_value));
}

// 每条射线独立合成；分段首尾的重叠层仅供计算梯度，跨段保留剩余透射率。
extern "C" __global__ void composite(
    const float *layers, int size, int count, int begin, int end,
    float step, float gradient_scale, float threshold, float *intensities, float *remaining)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = size * size;
    if (index >= plane) return;

    const int x = index % size, y = index / size;
    float intensity = intensities[index], transmission = remaining[index];
    for (int layer = begin; layer < end; ++layer) {
        const float *p = layers + layer * plane + index;
        if (*p <= threshold) continue;
        const float density = fminf((*p - threshold) / 430.f, 1.f);
        const float opacity = -expm1f(-density * 1.6f * step);
        // 面内边界用单边差分，内部用中心差分，与 CPU 的 numpy.gradient 一致。
        const float gx = (p[x < size - 1 ? 1 : 0] - p[x > 0 ? -1 : 0])
            * (x > 0 && x < size - 1 ? .5f : 1.f) * gradient_scale;
        const float gy = (p[y < size - 1 ? size : 0] - p[y > 0 ? -size : 0])
            * (y > 0 && y < size - 1 ? .5f : 1.f) * gradient_scale;
        const float gz = p[layer + 1 < count ? plane : 0] - p[layer > 0 ? -plane : 0];
        const float norm = sqrtf(gx * gx + gy * gy + gz * gz + 1.f);
        const float light = fminf(1.f, fmaxf(0.f, (.35f * gx + .45f * gy + .82f * gz) / norm));
        const float shade = (115.f + 120.f * light) * (.76f + .24f * density);
        intensity += transmission * opacity * shade;
        transmission *= 1.f - opacity;
    }
    intensities[index] = intensity;
    remaining[index] = transmission;
}
