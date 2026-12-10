import Aeneas

open Aeneas.Std

namespace CapturedFloatRange

def signedToF64 (value : IScalar ty) : Float :=
  Float.ofModel (Float.Model.ofInt value.val)

def f64ToI64 (value : Float) : I64 :=
  ⟨value.toModel.toInt64.toBitVec⟩

end CapturedFloatRange
