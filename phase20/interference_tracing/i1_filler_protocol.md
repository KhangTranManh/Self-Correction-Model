# I1 discovery control for neutral context

The prior pilot exceeded its fresh and oracle thresholds. Its archive-neutral conflict comparison F − A fell short of 15 percentage points. Archive text beat the fresh prompt by 9.22 points in a post-hoc comparison that changes both length and wording. This follow-up checks how sensitive that finding is to the content of neutral context.

Add F2, a museum description with two unrelated sentences, to all 640 matched variants from the original 40 discovery situations. Keep each earlier line at the original F tokenizer length and keep the current rule, observation, and candidate IDs verbatim. Check the earlier text for candidate tokens. Freeze all prompts before scoring. Reuse the verified original scores from the same checkpoint and inference setup. Check the new scores against scalar reference and save both raw logits for every prompt.

The primary diagnostic is F2 − F. Also report F2 − A and F2 − G. Use the same 10,000 paired bootstrap resamples over originals stratified by answer pair. Apply the correction over three contrasts separately for accuracy and logit margin. Report every answer pair and retain every original. As a post-hoc discovery follow-up on reused originals, this comparison does not reopen the original G0 decision or substitute for independent confirmation.
