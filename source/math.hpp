#pragma once
#include <cmath>
#include <cstddef>

namespace math {

constexpr float kPi = 3.14159265358979f;

inline float radians(float degrees) { return degrees * kPi / 180.0f; }

struct Mat4 {
    float m[4][4] = {};

    float* operator[](size_t i) { return m[i]; }
    const float* operator[](size_t i) const { return m[i]; }
};

inline Mat4 mat4Identity() {
    Mat4 res;
    res[0][0] = 1.0f; res[1][1] = 1.0f; res[2][2] = 1.0f; res[3][3] = 1.0f;
    return res;
}

inline Mat4 mat4Perspective(float fov, float aspect, float zNear, float zFar) {
    Mat4 res;
    float f = 1.0f / std::tan(fov / 2.0f);
    res[0][0] = f / aspect;
    res[1][1] = f;
    res[2][2] = zFar / (zNear - zFar);
    res[2][3] = (zFar * zNear) / (zNear - zFar);
    res[3][2] = -1.0f;
    return res;
}

inline Mat4 mat4Orthographic(float left, float right, float bottom, float top, float zNear, float zFar) {
    Mat4 res;
    res[0][0] = 2.0f / (right - left);
    res[0][3] = -(right + left) / (right - left);
    res[1][1] = 2.0f / (top - bottom);
    res[1][3] = -(top + bottom) / (top - bottom);
    res[2][2] = -1.0f / (zFar - zNear);
    res[2][3] = -zNear / (zFar - zNear);
    res[3][3] = 1.0f;
    return res;
}

inline Mat4 mat4Translate(float x, float y, float z) {
    Mat4 res = mat4Identity();
    res[0][3] = x; res[1][3] = y; res[2][3] = z;
    return res;
}

inline Mat4 mat4RotateX(float angle) {
    Mat4 res;
    res[0][0] = 1.0f; res[3][3] = 1.0f;
    res[1][1] = std::cos(angle); res[1][2] = -std::sin(angle);
    res[2][1] = std::sin(angle); res[2][2] = std::cos(angle);
    return res;
}

inline Mat4 mat4RotateY(float angle) {
    Mat4 res;
    res[1][1] = 1.0f; res[3][3] = 1.0f;
    res[0][0] = std::cos(angle); res[0][2] = std::sin(angle);
    res[2][0] = -std::sin(angle); res[2][2] = std::cos(angle);
    return res;
}

inline Mat4 mat4RotateZ(float angle) {
    Mat4 res;
    res[2][2] = 1.0f; res[3][3] = 1.0f;
    res[0][0] = std::cos(angle); res[0][1] = -std::sin(angle);
    res[1][0] = std::sin(angle); res[1][1] = std::cos(angle);
    return res;
}

inline Mat4 mat4Scale(float x, float y, float z) {
    Mat4 res;
    res[0][0] = x; res[1][1] = y; res[2][2] = z; res[3][3] = 1.0f;
    return res;
}

inline Mat4 mat4Multiply(const Mat4& a, const Mat4& b) {
    Mat4 res;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
                res[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    return res;
}

// Матрица вида = обратная к матрице модели камеры C = T * Ry * Rx * Rz,
inline Mat4 mat4View(const float position[3], float pitch, float yaw, float roll) {
    Mat4 rotation = mat4Multiply(mat4RotateZ(-roll),
                    mat4Multiply(mat4RotateX(-pitch), mat4RotateY(-yaw)));
    Mat4 translation = mat4Translate(-position[0], -position[1], -position[2]);
    return mat4Multiply(rotation, translation);
}

// Камера в точке eye смотрит на target вдоль -Z; используется для ориентации солнца.
inline Mat4 mat4LookAt(const float eye[3], const float target[3], const float up[3]) {
    float f[3] = { target[0] - eye[0], target[1] - eye[1], target[2] - eye[2] };
    float fLen = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    for (int k = 0; k < 3; ++k) f[k] /= fLen;

    float upDir[3] = { up[0], up[1], up[2] };
    if (std::fabs(f[0] * upDir[0] + f[1] * upDir[1] + f[2] * upDir[2]) > 0.999f) {
        upDir[0] = 0.0f; upDir[1] = 0.0f; upDir[2] = 1.0f;
    }

    float s[3] = {
        f[1] * upDir[2] - f[2] * upDir[1],
        f[2] * upDir[0] - f[0] * upDir[2],
        f[0] * upDir[1] - f[1] * upDir[0]
    };
    float sLen = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    for (int k = 0; k < 3; ++k) s[k] /= sLen;

    float u[3] = {
        s[1] * f[2] - s[2] * f[1],
        s[2] * f[0] - s[0] * f[2],
        s[0] * f[1] - s[1] * f[0]
    };

    Mat4 res = mat4Identity();
    for (int k = 0; k < 3; ++k) {
        res[0][k] = s[k];
        res[1][k] = u[k];
        res[2][k] = -f[k];
    }
    res[0][3] = -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]);
    res[1][3] = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
    res[2][3] = f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2];
    return res;
}

} // namespace math
