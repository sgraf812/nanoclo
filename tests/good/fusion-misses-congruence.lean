/-
Mechanism: wrapper fusion inlines a recursion wrapper whose two
applications are equal only by comparing the arguments.

`A.match_1 h := Acc.rec (fun _ _ _ => 0) h` is a recursion wrapper by its
name. `Da x hh g := A.match_1 hh` and `Db x hh g := A.match_1 (Acc.intro x g)`
are equal: both unfold to applications of `A.match_1` whose arguments are
equal by proof irrelevance. Their fused bodies are `Acc.rec _ hh` and `0`,
which are not convertible. The hypothesis `loop 25000 = 0` unfolds more
recursion wrappers than the limit, so the checker checks the declaration
again with fusion. A checker must accept this declaration.

For lean-kernel-arena:
  lean4export fusion-misses-congruence.lean > test.jsonl
  # declaration to check: fusion_incomplete
-/

set_option maxRecDepth 100000

def loop : Nat → Nat
  | 0 => 0
  | n + 1 => loop n

noncomputable def A.match_1 {x : Nat} (h : Acc Nat.lt x) : Nat :=
  Acc.rec (motive := fun _ _ => Nat) (fun _ _ _ => 0) h

noncomputable def Da (x : Nat) (hh : Acc Nat.lt x) (_ : ∀ y, y < x → Acc Nat.lt y) : Nat :=
  A.match_1 hh

noncomputable def Db (x : Nat) (_ : Acc Nat.lt x) (g : ∀ y, y < x → Acc Nat.lt y) : Nat :=
  A.match_1 (Acc.intro x g)

theorem fusion_incomplete (x : Nat) (hh : Acc Nat.lt x) (g : ∀ y, y < x → Acc Nat.lt y) :
    Da x hh g = Db x hh g :=
  (fun (_ : loop 25000 = 0) => Eq.refl (Da x hh g)) (Eq.refl _)
