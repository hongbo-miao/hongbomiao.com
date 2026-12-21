-- Prove a + b = b + a for all natural numbers, step by step with induction.
-- Induction: prove the claim for 0, then show "true for n" implies "true for n + 1".
-- `succ n` means n + 1, and `ih` is the claim assumed for n.
-- `rw [h]` rewrites the goal using equation h.
-- `Nat.add_succ` is how Lean defines addition: n + succ m = succ (n + m).

-- Auxiliary lemma 1: 0 + n = n
theorem my_zero_add (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Nat.add_succ, ih]

-- Auxiliary lemma 2: succ a + b = succ (a + b)
theorem my_succ_add (a b : Nat) : a.succ + b = (a + b).succ := by
  induction b with
  | zero => rfl
  | succ b ih => rw [Nat.add_succ, ih, Nat.add_succ]

-- Main theorem: a + b = b + a
theorem my_add_comm (a b : Nat) : a + b = b + a := by
  induction b with
  | zero => rw [Nat.add_zero, my_zero_add]
  | succ b ih => rw [Nat.add_succ, ih, my_succ_add]

def main : IO Unit :=
  IO.println s!"3 + 5 = {3 + 5}, 5 + 3 = {5 + 3}"
