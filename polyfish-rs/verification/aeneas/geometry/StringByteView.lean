module
public import Aeneas
@[expose] public section

open Aeneas Aeneas.Std Result

namespace PolyfishStringView

def bytes (text : String) (fits : text.toByteArray.size ≤ Usize.max) : Str :=
  Slice.from (text.toByteArray.toList.map
    (fun byte => U8.ofNatCore byte.toNat (by simpa using UInt8.toNat_lt byte))) (by
      simpa [ByteArray.length_toList] using fits)

def view (text : String) : Result Str :=
  if fits : text.toByteArray.size ≤ Usize.max then ok (bytes text fits)
  else fail .panic

end PolyfishStringView
