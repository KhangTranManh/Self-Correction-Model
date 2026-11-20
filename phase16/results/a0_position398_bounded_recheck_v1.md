# Position 398: bounded oracle recheck

The frozen prompt asks for the largest prime factor followed by the largest
proper divisor; negative integer inputs use their absolute value. Non-integral
floats produce the exact stated message. The amended implementation follows
that ordering and message for its six existing cases.

`python -B phase16/scripts/check_a0_position398_amendment.py` checks the frozen
bank, prompt, inventory, amendment and existing oracle-evidence hashes, then
compares both amended implementations with a third implementation based on
enumerating proper divisors. On this workspace it passed 1,010 comparisons:
integers -500 through -2 and 2 through 500, selected integer and float inputs,
and the six existing cases. Counts include repeated inputs.

This is bounded differential evidence, not a proof for all numbers, a new
model run, or an independent human review. The prompt does not explicitly
specify the result for 0 or ±1; these values are outside this recheck. NaN,
infinity, very large inputs and performance are also outside its scope.
The existing amendment-independent-review gate remains pending. No correction
is admitted; the history, near-duplicate, implementation and human-approval
gates remain open. No GPU or protected data was used.
