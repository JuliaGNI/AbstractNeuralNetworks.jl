- **`Base.hash(c::Chain, h::UInt)` hashes the chain's layers**, matching `Chain`'s value-based
  `==` and `isequal` so that equal chains containing layers with array fields (such as
  `PolynomialLayer`, `MaskedAffine` or `FixedLinear`) produce equal hashes.
