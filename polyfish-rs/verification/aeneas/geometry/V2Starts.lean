import V2Layout
import V2Home
open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve QuotaProof PolyfishGeometry

namespace V2
set_option maxHeartbeats 4000000
set_option maxRecDepth 4000

open BoardConstruction

structure SeatOK (kind : MapType) (w : I32) (h : v2.Home) (cap : coords.Coords) (t : TribeType) : Prop where
  pos : Canonical w h.start.capital cap
  fits : Fits w h.start
  aligned : Aligned kind w h.start
  need : Need t h.start.resource h.start.terrain h.start.count

structure Chosen (p : Plan) (cfg : MapGenSettings) : Prop where
  bounds : Bounds p
  kind : p.kind = cfg.map_type
  width : cfg.size.get_size = ok p.width
  count : cfg.tribes.val.length ≤ 6
  homes : p.homes.val.length = cfg.tribes.val.length
  caps : p.capitals.val.length = cfg.tribes.val.length
  seat : ∀ i (hi : i < p.homes.val.length) (hc : i < p.capitals.val.length)
    (ht : i < cfg.tribes.val.length), SeatOK p.kind p.width p.homes.val[i] p.capitals.val[i] cfg.tribes.val[i]
  apart : ∀ i (hi : i < p.capitals.val.length) j (hj : j < p.capitals.val.length) k,
    k ∈ squareSites p.capitals.val[i].idx.val 1 p.width.val →
    k ∈ squareSites p.capitals.val[j].idx.val 1 p.width.val → i = j

end V2
