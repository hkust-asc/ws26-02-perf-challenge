// Shared by legacyflow.cu and pack.cpp. See "packed transfers" in legacyflow.cu.
#pragma once
static constexpr int CHN = 32768;                 // values per chunk
static constexpr double IN_MAX = 2.0, OUT_MAX = 4.0;
static constexpr double IN_ONE = 1073741824.0, OUT_ONE = 536870912.0;  // 2^30, 2^29

bool pack_host(const double* v, int* q, int n);
void unpack_host(const int* q, double* v, int n);
double copy_norm(const double* from, double* to, int rows, int D);
double gram_norm(const double* M, int D);
