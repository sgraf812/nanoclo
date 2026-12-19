/-
Mechanism: the K rule of `Eq.rec` decides reduction by a conversion of
types, inside a comparison where unfolding first misses the equality.

  def f (_ : Nat) {x} (h : Acc Nat.lt x) : Nat := Acc.rec (fun _ _ _ => 0) h
  def g (_ : Nat) (e : Nat) : Nat := e

`s` takes 1000 steps of `Nat.rec` to reach 1000, and `t` is the literal
1001, so comparing the arguments of `g` fails after 1000 steps and `g`
unfolds. The theorem states

  ∀ x (hh : Acc Nat.lt x) g' (h : f 0 hh = f 0 (Acc.intro x g')),
    g s (g s (Eq.rec 5 h)) = g t (g t 5)

`Eq.rec 5 h` reduces to `5` by the K rule, which compares the type of `h`
with `f 0 hh = f 0 hh`. Comparing the arguments of `f` answers yes by proof
irrelevance; unfolding `f` first leaves `Acc.rec _ hh` against `0`. A
checker must accept this declaration.

For lean-kernel-arena:
  lean4export k-rule-under-unfolding.lean > test.jsonl
  # declaration to check: kernel_k_rule_under_unfolding
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0

noncomputable def f (_ : Nat) {x : Nat} (h : Acc Nat.lt x) : Nat :=
  Acc.rec (motive := fun _ _ => Nat) (fun _ _ _ => 0) h
def g (_ : Nat) (e : Nat) : Nat := e

run_elab do
  let n := 1000
  let same := 0
  let nat := mkConst ``Nat
  let motive := Expr.lam `x nat nat .default
  let step := Expr.lam `x nat (Expr.lam `ih nat (mkApp (mkConst ``Nat.succ) (.bvar 0)) .default) .default
  let s := mkApp4 (mkConst ``Nat.rec [1]) motive (mkRawNatLit 0) step (mkRawNatLit n)
  let t := mkRawNatLit (if same == 1 then n else n + 1)
  let lt := mkConst ``Nat.lt
  let acc (y : Expr) := mkApp3 (mkConst ``Acc [1]) nat lt y
  -- under binders x, hh: x = bvar 1
  let gTy := Expr.forallE `y nat (.forallE `h (mkApp2 lt (.bvar 0) (.bvar 2)) (acc (.bvar 1)) .default) .default
  -- a, b with x, hh, g at the given indices
  let a (x hh : Nat) := mkApp3 (mkConst ``f) (mkRawNatLit 0) (.bvar x) (.bvar hh)
  let b (x g : Nat) := mkApp3 (mkConst ``f) (mkRawNatLit 0) (.bvar x)
    (mkApp4 (mkConst ``Acc.intro [1]) nat lt (.bvar x) (.bvar g))
  -- under x, hh, g: x=2, hh=1, g=0
  let hTy := mkApp3 (mkConst ``Eq [1]) nat (a 2 1) (b 2 0)
  -- under x, hh, g, h: x=3, hh=2, g=1, h=0
  let eqMotive := Expr.lam `y nat (Expr.lam `e (mkApp3 (mkConst ``Eq [1]) nat (a 4 3) (.bvar 0)) nat .default) .default
  let E := mkAppN (mkConst ``Eq.rec [1, 1]) #[nat, a 3 2, eqMotive, mkRawNatLit 5, b 3 1, .bvar 0]
  let k := 2
  let lhs := k.fold (fun _ _ e => mkApp2 (mkConst ``g) s e) E
  let rhs := k.fold (fun _ _ e => mkApp2 (mkConst ``g) t e) (mkRawNatLit 5)
  let bind (bd : Expr → Expr → Expr) (body : Expr) : Expr :=
    bd nat (bd (acc (.bvar 0)) (bd gTy (bd hTy body)))
  let ty := bind (fun d b => .forallE `a d b .default) (mkApp3 (mkConst ``Eq [1]) nat lhs rhs)
  let val := bind (fun d b => .lam `a d b .default) (mkApp2 (mkConst ``Eq.refl [1]) nat lhs)
  Lean.addDecl (.thmDecl { name := `kernel_k_rule_under_unfolding, levelParams := [], type := ty, value := val })
