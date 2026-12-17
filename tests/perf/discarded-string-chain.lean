/-
Mechanism: comparing a string literal with a string built from
constructors, at every step of an unfold chain whose last constant
discards the strings.

Write `"aⁿ"` for the string literal of n letters `a`, and `mkStr n` for
`String.ofList` of n letters `b`, built one letter per recursor step.
Deciding `"aⁿ"` and `mkStr n` unequal requires the literal in constructor
form, a list of n characters, and then fails at the first character.

`f i t := f (i+1) (T.wrap t)` for i < L, and `f L t := Box.box`. The
declaration compares

  f 0 (T.base "aⁿ")   with   f 0 (T.base (mkStr n))

Unfolding the chain answers in Θ(L). Comparing the arguments of each `f i`
first meets the literal against `mkStr n` at each of the L steps, and a
checker that converts the literal to constructor form each time spends
Θ(n) on each, for Θ(L·n). Running at L, 4L separates a cost that is
constant in L from one that grows with L·n.

For lean-kernel-arena:
  lean4export discarded-string-chain.lean > test.jsonl
  # declaration to check: kernel_discarded_string_chain
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive T where
  | base : String → T
  | wrap : T → T

inductive Box where
  | box : Box

noncomputable def bs (m : Nat) : List Char :=
  Nat.rec (motive := fun _ => List Char) [] (fun _ ih => 'b' :: ih) m

noncomputable def mkStr (m : Nat) : String := String.ofList (bs m)

run_elab do
  let n := 100000
  let l := 1000
  let tTy := mkConst ``T
  let ty := Expr.forallE `t tTy (mkConst ``Box) .default
  let fName (i : Nat) : Name := .mkSimple s!"f{i}"
  Lean.addDecl (.defnDecl {
    name := fName l, levelParams := [], type := ty
    value := .lam `t tTy (mkConst ``Box.box) .default
    hints := .regular 1, safety := .safe })
  for j in [0:l] do
    let i := l - 1 - j
    Lean.addDecl (.defnDecl {
      name := fName i, levelParams := [], type := ty
      value := .lam `t tTy (mkApp (mkConst (fName (i+1))) (mkApp (mkConst ``T.wrap) (.bvar 0))) .default
      hints := .regular (l - i + 1).toUInt32, safety := .safe })
  let lit := mkStrLit (String.ofList (List.replicate n 'a'))
  let lhs := mkApp (mkConst (fName 0)) (mkApp (mkConst ``T.base) lit)
  let rhs := mkApp (mkConst (fName 0)) (mkApp (mkConst ``T.base) (mkApp (mkConst ``mkStr) (mkRawNatLit n)))
  Lean.addDecl (.thmDecl {
    name := `kernel_discarded_string_chain, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Box) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Box) lhs })
