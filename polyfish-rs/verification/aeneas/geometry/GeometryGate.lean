import Geometry

open Aeneas Aeneas.Std

set_option maxHeartbeats 5000000
set_option maxRecDepth 8192

attribute [local cbv_eval] U32.max_eq bind_ok bind_tc_ok alloc.vec.Vec.from_val
attribute [local cbv_opaque] Aeneas.Std.bind Result.ok

theorem right_edge_neighborhood :
    Aeneas.Std.bind (polyfish.functions.get_square_indices 10#i32 1#i32 11#i32)
      (fun sites => Result.ok sites.val) =
        Result.ok [9#i32, 10#i32, 20#i32, 21#i32] := by
  cbv

#print axioms right_edge_neighborhood
