#ifndef GUFO_MODELS_QWEN_MICA_CODEBOOK_HPP_
#define GUFO_MODELS_QWEN_MICA_CODEBOOK_HPP_

#include <array>
#include <cstddef>
#include <string_view>

namespace gufo::models::qwen::mica {

// Derived once from Qwen/Qwen3.5-4B (revision
// 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a), matching mica/codebook_255.json.
inline constexpr std::size_t kMaxCandidates = 255;

inline constexpr std::array<std::string_view, 2> kNoulLabels = {
    "No",
    "Yes",
};

inline constexpr std::array<std::string_view, kMaxCandidates> kOptionLabels = {
    "A",  "B",  "C",  "D",  "E",  "F",  "G",  "H",  "I",  "J",  "K",  "L",
    "M",  "N",  "O",  "P",  "Q",  "R",  "S",  "T",  "U",  "V",  "W",  "X",
    "Y",  "Z",  "a",  "b",  "c",  "d",  "e",  "f",  "g",  "h",  "i",  "j",
    "k",  "l",  "m",  "n",  "o",  "p",  "q",  "r",  "s",  "t",  "u",  "v",
    "w",  "x",  "y",  "z",  "AA", "AB", "AC", "AD", "AE", "AF", "AG", "AH",
    "AI", "AJ", "AK", "AL", "AM", "AN", "AO", "AP", "AQ", "AR", "AS", "AT",
    "AU", "AV", "AW", "AX", "AY", "AZ", "BA", "BB", "BC", "BD", "BE", "BF",
    "BG", "BH", "BI", "BJ", "BK", "BL", "BM", "BN", "BO", "BP", "BR", "BS",
    "BT", "BU", "BV", "BW", "BX", "BY", "CA", "CB", "CC", "CD", "CE", "CF",
    "CG", "CH", "CI", "CK", "CL", "CM", "CN", "CO", "CP", "CR", "CS", "CT",
    "CU", "CV", "CW", "CX", "CY", "DA", "DB", "DC", "DD", "DE", "DF", "DG",
    "DH", "DI", "DJ", "DK", "DL", "DM", "DN", "DO", "DP", "DR", "DS", "DT",
    "DU", "DV", "DW", "DX", "DY", "EA", "EB", "EC", "ED", "EE", "EF", "EG",
    "EH", "EI", "EK", "EL", "EM", "EN", "EO", "EP", "EQ", "ER", "ES", "ET",
    "EU", "EV", "EW", "EX", "EZ", "FA", "FB", "FC", "FD", "FE", "FF", "FG",
    "FH", "FI", "FK", "FL", "FM", "FN", "FO", "FP", "FR", "FS", "FT", "FU",
    "FW", "FX", "FY", "GA", "GB", "GC", "GD", "GE", "GF", "GG", "GH", "GI",
    "GL", "GM", "GN", "GO", "GP", "GR", "GS", "GT", "GU", "GV", "GW", "GX",
    "GY", "HA", "HB", "HC", "HD", "HE", "HF", "HG", "HH", "HI", "HK", "HL",
    "HM", "HN", "HO", "HP", "HQ", "HR", "HS", "HT", "HU", "HV", "HW", "HX",
    "HY", "HZ", "IA", "IB", "IC", "ID", "IE", "IF", "IG", "IH", "II", "IJ",
    "IK", "IL", "IM",
};

}  // namespace gufo::models::qwen::mica

#endif  // GUFO_MODELS_QWEN_MICA_CODEBOOK_HPP_
