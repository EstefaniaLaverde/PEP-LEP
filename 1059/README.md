# 1059/: LinCodeWeightInv (third-party)

This is a vendored copy of **LinCodeWeightInv**, a SIMD-optimized C++ library for computing
weight characteristics of linear codes over finite fields: weight distribution, minimum
distance, and counting or searching codewords of a given weight. It was published as ACM
TOMS Algorithm 1059 (Pashinska-Gadzheva & Bouyukliev). It is third-party code and is not
part of the thesis work. It is covered by its authors' terms (ACM TOMS
algorithms are distributed under the ACM Software License Agreement).

The only project-specific addition is the bridge:

- `Src/testProgram/LinCodeBridge.cpp` is a small CLI (`lincode_bridge spectrum | less_than |
  equal <matrix_file> [W]`) used by
  `code/strategies/06_planted_codeword_repair_isolation/lincodeweightinv_analysis.ipynb`.
  It reads its own simple matrix format, because the library's file reader parses at most
  two digits per field element and would corrupt `q = 127` matrices. The header comment in
  the file has the details.
- `Src/testProgram/lincode_bridge` is the compiled bridge binary (macOS).

Contents:

- `Src/`: library sources (`src/`, `include/`), the prebuilt static library
  (`lib/LinCodeWeightInv.a`), the authors' test programs (`testProgram/`, `testFiles/`) and
  their prebuilt test binaries (`build/`).
- `userManual/` and `userManual.pdf`: the authors' manual, covering compilation, input
  format, and the supported field sizes.

The build instructions for the bridge are in the setup cell of the notebook above.
