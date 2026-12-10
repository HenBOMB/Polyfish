import ResourcePreparationProof
import ResourceChoiceProof

open Aeneas Aeneas.Std Result

namespace ResourceWiring

abbrev Binary32 := Float32.Model

def stringBytes (tag : String) : List U8 :=
  tag.toByteArray.toList.map (fun b => ⟨BitVec.ofNat 8 b.toNat⟩)

def asStr (tag : String) : Result Str :=
  let bytes := stringBytes tag
  if h : bytes.length ≤ Usize.max then ok (.from bytes h) else fail .maximumSizeExceeded

def decodeBytes (bytes : List U8) : Option String :=
  String.fromUTF8? ⟨(bytes.map fun b => UInt8.ofNat b.val).toArray⟩

def fromStr (tag : Str) : Result String :=
  match decodeBytes tag.val with
  | some text => ok text
  | none => fail .panic

def count64 (count : Usize) : UInt64 := UInt64.ofNat count.val

def countUsize (count : UInt64) : Usize := ⟨BitVec.ofNat System.Platform.numBits count.toNat⟩

def borrowTag (tag : Option String) : Result (Option Str) := do
  match tag with
  | none => ok none
  | some value =>
    let bytes ← asStr value
    ok (some bytes)

end ResourceWiring

namespace polyfish

open ResourceWiring

def core.str.Str.is_empty (text : Str) : Result Bool := ok text.val.isEmpty

def Str.Insts.CoreCmpPartialEqStr.eq (a b : Str) : Result Bool := ok (decide (a = b))

def alloc.string.String.as_str := asStr

def alloc.string.String.Insts.CoreConvertFromShared0Str.from := fromStr

def mapgen.resource_probability.chance := ResourceProbability.chance

def mapgen.resource_probability.capped (chance : Binary32) (count : Usize) (countTag : Bool) : Result Binary32 :=
  ok (ResourceProbability.capped chance (count64 count) countTag)

def dotnet_rng.DotNetRandom.next_float := PolyfishNextFloat.nextFloatModel

def mapgen.resource_rolls.field (sample fruit farm : Binary32) (farmTag : Str) (count : Usize)
    (countFruit countFarm : Bool) : Result (Option Str × Usize) := do
  let farmName ← fromStr farmTag
  let (tag, count) := CapturedResourceRolls.field sample fruit farm farmName (count64 count) countFruit countFarm
  let tag ← borrowTag tag
  ok (tag, countUsize count)

def mapgen.resource_rolls.single (sample threshold : Binary32) (tag : Str) (count : Usize)
    (countTag : Bool) : Result (Option Str × Usize) := do
  let tagName ← fromStr tag
  let (tag, count) := CapturedResourceRolls.single sample threshold tagName (count64 count) countTag
  let tag ← borrowTag tag
  ok (tag, countUsize count)

end polyfish
