/* out = (8-bit rows W, one scale each) x + bias. Built into engine.js as base64 (a plain JavaScript version stands beside it):
   clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry,--import-memory,--strip-all -o mul.wasm mul.c && base64 -w0 mul.wasm */
#include <wasm_simd128.h>
__attribute__((export_name("mul"))) void mul(const signed char *W, const float *s, const float *x, float *out, const float *bias, int rows, int cols) {
  for (int r = 0; r < rows; r++, W += cols) {
    v128_t a = wasm_f32x4_splat(0), b = a, c = a, d = a;                       /* cols is a multiple of 16 */
    for (int i = 0; i < cols; i += 16) {
      v128_t w = wasm_v128_load(W + i), l = wasm_i16x8_extend_low_i8x16(w), h = wasm_i16x8_extend_high_i8x16(w);
      a = wasm_f32x4_add(a, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(l)), wasm_v128_load(x + i)));
      b = wasm_f32x4_add(b, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(l)), wasm_v128_load(x + i + 4)));
      c = wasm_f32x4_add(c, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(h)), wasm_v128_load(x + i + 8)));
      d = wasm_f32x4_add(d, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(h)), wasm_v128_load(x + i + 12)));
    }
    a = wasm_f32x4_add(wasm_f32x4_add(a, b), wasm_f32x4_add(c, d));
    out[r] = (wasm_f32x4_extract_lane(a, 0) + wasm_f32x4_extract_lane(a, 1) + wasm_f32x4_extract_lane(a, 2) + wasm_f32x4_extract_lane(a, 3)) * s[r] + (bias ? bias[r] : 0);
  }
}
