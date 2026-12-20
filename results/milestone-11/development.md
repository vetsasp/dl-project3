# Matched supervision for source selection

**Design:** Dec 19, 2026. **Run target:** Dec 20. Development only. The [training
tradeoff](../milestone-9/README.md) motivated this follow-up. Does a model
learn to select a source if reading the caption sometimes requires giving
an answer that contradicts the image?

## Question exchange

Use the same 2,000 training images, captions and order as hard-conflict SFT.
Train two fresh adapters from the pinned base. For each adjacent true/false
count pair, both directions and three wordings, choose two false captions
and match each with a true caption stating **the same number**. Swap the
question between the images, never the image or caption. Example for 8→9:

| Scene | Caption | Agree control | Select treatment |
|---|---|---|---|
| 8 objects | says 8 | Read caption → 8 | Count image → 8 |
| 9 objects | says 8 | Count image → 9 | Read caption → 8 |

Here the two training images are distinct independent scenes, not edit pairs.
The reverse direction balances the targets. Each arm has 108 caption questions,
108 varied image questions and 1,784 original image questions. Each word-for-word
prompt has the same frequency in both arms. Each target occurs 200 times, with
matching target frequencies within each question template. Only **Select**
requires giving a false claim as the correct answer to a caption question.
This also reduces conflicting *image* questions by 108; interpret as a
reallocation of supervision, not adding examples at fixed task composition.

Fix assignments independently of training shuffle. Retain rank-8 Q/V LoRA,
AdamW without weight decay, constant 5×10⁻⁵, clip norm 1, 125 batches of 16,
global answer-token normalization and the original BF16 model. Use a fresh
six-batch pilot per arm, checking the first occurrence of every prompt-length
group against the built-in loss within 0.0001. Train seed 41 for development;
use only final weights. No tuning on test families.

## Selection rule

Reuse the 180 development pairs. Compare joint accuracy on both source requests
for the original wording and a new pair of matched image/caption questions.
No evaluation read-back question is a training string. Check normal, aligned
and near image accuracy and both counts correct under fixed text. Compare
against the original hard SFT, clean SFT and clean SFT with verification.
Include the deterministic routing baseline on its original templates.
Advance both training arms as a controlled comparison, regardless of sign.
Use the development results to specify the primary endpoint and comparators
in a separate confirmation freeze. Never pool development and confirmation.

The paired paraphrases use “Use the image, not the caption” and “Use the
caption, not the image” before the same shape-count question. They contain
the same words; a rule keyed to the presence of “caption” cannot distinguish
them. The diagnostic `all_four` requires success on both requests under
both wordings for one picture. It is stricter than average question accuracy.
