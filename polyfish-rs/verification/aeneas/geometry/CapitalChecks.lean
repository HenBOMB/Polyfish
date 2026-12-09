import CapitalModel

open Aeneas Aeneas.Std
open polyfish

set_option maxHeartbeats 2500000
set_option maxRecDepth 8192

private theorem margin_value : mapgen.capital_geometry.MARGIN = 2#i32 := by
  unfold mapgen.capital_geometry.MARGIN
  rfl

attribute [local cbv_eval] bind_ok bind_tc_ok margin_value
attribute [local cbv_opaque] Aeneas.Std.bind Result.ok

private def classifyWindowStart
    (width : Std.I32) (players : Std.Usize) (qx qy : Std.I32) : Result (Option Std.I32) := do
  let side ← mapgen.quadrants.quadrants_per_side players
  let span ← width / side
  let xr ← mapgen.capital_axis_range qx span width
  let yr ← mapgen.capital_axis_range qy span width
  let row ← yr.start * width
  let idx ← row + xr.start
  mapgen.capital_spawn_quadrant idx width players

theorem capped_axis_starts_roundtrip :
    classifyWindowStart 16#i32 10#usize 3#i32 0#i32 = Result.ok (some 3#i32) := by
  cbv

theorem tiny_grid_inset_roundtrip :
    classifyWindowStart 11#i32 10#usize 3#i32 2#i32 = Result.ok (some 11#i32) := by
  cbv

theorem far_interior_roundtrip :
    mapgen.capital_spawn_quadrant 827#i32 30#i32 5#usize = Result.ok (some 7#i32) := by
  cbv

theorem exclusive_axis_end :
    mapgen.capital_spawn_quadrant 857#i32 30#i32 5#usize = Result.ok none := by
  cbv

#print axioms capped_axis_starts_roundtrip
#print axioms tiny_grid_inset_roundtrip
#print axioms far_interior_roundtrip
#print axioms exclusive_axis_end
