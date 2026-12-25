# My Learnings

## Put the instruction after the text with small models (SLMs)

With small models like TinyLlama, put the long text first and the instruction last.

- Instruction first → the model just continues the long text (it wrote more report instead of a summary).
- Instruction last → it follows the instruction (it wrote a one-line summary).
- Why: the model predicts the next words from what it read last, and small models give most weight to recent words.
