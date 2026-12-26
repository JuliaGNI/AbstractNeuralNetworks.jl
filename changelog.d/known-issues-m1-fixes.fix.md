- **`DictionaryLayer` and `ProductLayer` reject `Bool` channel and pair indices with an
  `ArgumentError`.** Because `Bool <: Integer`, `true` previously passed the index check and
  selected channel or coordinate `1` instead of raising an error (K10).
