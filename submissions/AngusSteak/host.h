#pragma once
#include <cstddef>

void host_copy(double* dst, const double* src, size_t n);
double host_narrow(float* dst, const double* src, size_t n);  // returns max |src|
void host_widen(double* dst, const float* src, size_t n);
