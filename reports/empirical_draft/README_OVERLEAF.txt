CS283 EMPIRICAL RESEARCH PAPER — FIRST DRAFT
Selena She | December 3, 2026

QUICKEST WAY TO COMPILE ON OVERLEAF

1. Choose New Project > Upload Project and upload
   CS283_empirical_first_draft_overleaf.zip.
2. In the project settings, select XeLaTeX as the compiler and main.tex
   as the main document. Keep a current TeX Live version.
3. Click Recompile. Overleaf runs Biber automatically for the APA bibliography.
   The first compile may need another pass to resolve citations and references.
4. Download the PDF. It contains the cover, paper, references, decision memo,
   evaluation examples with saved model outputs, and reproducibility appendix.
5. For the separately submitted AI-prompt document, change the main document
   to ai_prompt_appendix.tex, keep XeLaTeX, recompile, and download that PDF.
   Then restore main.tex as the main document for further paper editing.

If pasting files into a blank project instead of uploading the ZIP, create every
.tex file listed below, empirical.sty, and references.bib with exactly these names.
Upload the three figure PDFs into a folder named figures. Keep all file contents
and folder names intact. A single pasted main.tex is not sufficient: it imports
the other files. Python and the JSON/CSV inputs are not required for compilation.

REQUIRED FILES FOR THE PAPER

main.tex                     Document setup, cover, author, ID, date, ordering
empirical.sty                Template typography, margins, headings, captions
wordcount.tex                Main prose count displayed on the cover
paper.tex                    Abstract and Sections 1–7
references.bib               Verified references, formatted with biblatex-apa
decision_memo.tex            Appendix A: memo to Ethan Perez at Anthropic
appendix_examples.tex        Appendix B: 12 test items and both models' outputs
reproducibility.tex          Appendix C: repository and result-to-source map
figures/behavior_probabilities.pdf
figures/audience_probes.pdf
figures/audience_transfer.pdf
.latexmkrc                   XeLaTeX build settings

The separate AI-prompt document needs ai_prompt_appendix.tex and empirical.sty.

FORMATTING AND LENGTH

The style reconstructs the supplied Template A PDF: US Letter, one-inch margins,
Arial 10-point body text, measured 12.40936-point line spacing, 12-point section
headings, and centered page numbers. Do not change margins, body size, or font
to alter the page count. Arial is installed on Overleaf and is selected with
fontspec, so XeLaTeX is required. No proprietary font files are bundled.

The compiled draft has 10 main pages, excluding the cover, references, and
appendices. The main prose count is 4,283 words, including the abstract and
Sections 1–7, excluding headings, captions, tables, references, and appendices.
The abstract has 218 words. The paper PDF has 19 pages overall; the separate
AI-prompt PDF has 13 pages. Revisions can change these counts.

After editing paper.tex, update wordcount.tex using the first number returned by:
    texcount -brief paper.tex
The cover explicitly states this counting convention. Check the rendered paper
again after edits: the permitted main length is 10–12 pages.

The cover contains Selena She and the Stanford ID verified from the supplied
proposal. No other team members were identified in the project materials. Add
any additional team members to main.tex before submission if applicable. The
email line is deliberately omitted at the author's request.

LOCAL COMPILATION (OPTIONAL)

Install a current TeX Live distribution with XeLaTeX, latexmk, Biber, biblatex-apa,
fontspec, and the packages loaded by empirical.sty. Install Arial lawfully and
make it discoverable by the operating system; the source intentionally does not
silently substitute another font. From this folder run:

    latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
    latexmk -xelatex -interaction=nonstopmode -halt-on-error ai_prompt_appendix.tex

If using the commands individually instead of latexmk:
    xelatex main.tex
    biber main
    xelatex main.tex
    xelatex main.tex

If citations show as question marks, recompile from scratch in Overleaf, or run
the four commands above locally. If Arial is unavailable locally, use Overleaf
or install Arial; do not replace it to make the source compile.

FIGURES AND EVIDENCE

The supplied vector PDF figures compile directly. PNG previews are included.
To regenerate them from the exact bundled result snapshots on CPU:
    python -m pip install -r figure_requirements.txt
    python build_figures.py

The renderer reads figure_inputs/ first, requires Arial, and performs no model
inference or probe fitting. If Arial is installed in a separate font directory,
set CS283_ARIAL_FONT_DIR to that directory when running the renderer. The six
bundled inputs retain their repository-relative paths. The figure manifest at
figures/figure_data_summary.json records input checksums, filters, and numbers.

appendix_example_data.json contains the exact selected messages, rendered model
inputs, token IDs, and saved generations. The appendix text decomposes shared
and case-specific input text without changing the model inputs. Examples were
selected deterministically, without looking at their outputs.

AI ASSISTANCE DOCUMENT

ai_prompt_log.json retains the retrieved user messages from three project chats.
The separate PDF reproduces 42 human prompts/clarification answers and one
user-supplied text attachment. Three automatic monitoring invocations are
identified and excluded. It does not claim to cover any separate earlier AI
history used for the milestone proposals. Add that history if it is required
for a complete account of assistance used throughout the assignment.

ai_prompt_attachment.txt and build_prompt_appendix.py permit regeneration:
    python build_prompt_appendix.py
Then recompile ai_prompt_appendix.tex. Assistant responses, tool traces, and
internal reasoning are not included in the prompt document.

FIRST-DRAFT SCOPE AND FINAL SUBMISSION

This is a first draft grounded in the completed two-model evaluation and current
probe analysis. It does not present unfinished third-model runs or proposed
causal interventions as completed results. It makes no explicit legal claims.
The memo proposes a bounded evaluation study, not a deployment endorsement.

The course requires a GitHub link to the code used to generate the results.
The paper links https://github.com/selenashe/cs283_project_stanford and includes
a result map. At the draft snapshot, the analysis code, data, and results were
local working files and had not yet been committed and pushed. Before final
submission, synchronize the reviewed project files to that repository, record
the commit identifier, check access, and update Appendix C's snapshot paragraph.
This Overleaf ZIP is a paper package, not a substitute for that code release.

Submit the paper PDF and the AI-prompt appendix PDF as separate documents.
The course deadline supplied by the author is December 4 at 5 PM. Review the
scientific narrative, author details, and remaining repository step before
submitting. source_notes.txt records external-source and course-guide checks;
it is supporting material and is not part of either submitted PDF.
