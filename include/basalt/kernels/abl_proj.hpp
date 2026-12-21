#pragma once

#include <cstdint>
#include <string>

namespace basalt::kernels {

bool abl_proj_load(const std::string& spec, int n_embd, std::string& summary, std::string& err);
void abl_proj_clear();
bool abl_proj_on();
bool abl_proj_covers(int64_t layer, int site);
void abl_proj_rows(float* y, int ld, int rows, int64_t layer, void* stream, int site);
void abl_proj_rows_bf16(uint16_t* y, int ld, int rows, int64_t layer, void* stream, int site);

}  // namespace basalt::kernels
