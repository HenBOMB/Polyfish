import StructureTag

open Aeneas Aeneas.Std Result
open polyfish

namespace FinalStructureFrameProof

theorem preserve_exact {Structures : Type u} {Finish : Type v}
    (finish : core.ops.function.FnMut Finish Unit Unit)
    (structures : Structures) (initial : Finish) :
    mapgen.final_structure_frame.preserve finish structures initial = (do
      let (_, after) ← finish.call_mut initial ()
      ok (structures, after)) := by rfl

theorem preserve_success {Structures : Type u} {Finish : Type v}
    (finish : core.ops.function.FnMut Finish Unit Unit)
    (structures : Structures) (initial after : Finish)
    (result : finish.call_mut initial () = ok ((), after)) :
    mapgen.final_structure_frame.preserve finish structures initial = ok (structures, after) := by
  simp [preserve_exact, result, bind_ok]

#print axioms preserve_exact
#print axioms preserve_success

end FinalStructureFrameProof
