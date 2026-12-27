# Crediting an AI system that did most of the work

Checked 2026-12-27. Evidence labels:

- **[P]** primary page opened in this session; quotes are copied from it.
- **[S]** seen only through a secondary source or search extract, because the primary page refused automated access. Check it by hand before relying on it.

## 1. Short answer

- Every mainstream venue whose authorship rule was found says an AI cannot be an author. This includes arXiv, where a paper with Claude in the author field was revised to remove it.
- Heavy AI use is permitted at most of them. The duty is to disclose it, and the human carries full responsibility.
- The closest precedent (Schwartz, arXiv 2601.02484) has a human-only author field, "AI Research Assistant: Claude Opus 4.5 (Anthropic)" on the title page, a sentence in the abstract, and a contribution paragraph saying Claude did all calculations and manuscript preparation.
- Real AI authorship is available only at specialist venues.

## 2. Venue policies

| Venue | AI as author? | Operative sentence | Disclosure rule | Source and date |
|---|---|---|---|---|
| arXiv | No | "generative AI language tools should not be listed as an author; instead authors should refer to (1)." | (1): "continue to require authors to report in their work any significant use of sophisticated tools [...] we now include in particular text-to-text generative AI" | [P] https://info.arxiv.org/help/moderation/index.html (no date found). First announced 2023-01-31: https://blog.arxiv.org/2023/01/31/arxiv-announces-new-policy-on-chatgpt-and-similar-tools/ |
| Nature Portfolio / Springer Nature | No | "Large Language Models (LLM), such as ChatGPT, do not currently satisfy our authorship criteria. An attribution of authorship carries with it accountability for the work, which cannot be effectively applied to LLMs" | Search extracts: document in Methods; newer group guidance asks for an "AI Use Declaration" at the end of the paper [S] | Policy pages returned HTTP 503. Quote is [P] from a 2023 Springer Nature journal correction: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9993712/fullTextXML. Its head of journals policy describes "new editorial policies" in 2026 [P]: https://www.timeshighereducation.com/node/744859. **The current text was not read.** |
| Science (AAAS) | No [S] | "AI-assisted technologies [...] do not meet the Science journals' criteria for authorship and therefore may not be listed as authors or coauthors" [S] | Note use "in the cover letter and in the acknowledgments section of the manuscript" [S] | https://www.science.org/content/page/science-journals-editorial-policies returned HTTP 403. **Not read directly.** |
| ICMJE | No | "Authors should not list AI and AI-assisted technologies as an author or co-author, nor cite AI as an author." | Writing help goes in acknowledgments; data collection, analysis or figure generation goes in methods; also state it in the cover letter | [P] https://www.icmje.org/recommendations/browse/roles-and-responsibilities/defining-the-role-of-authors-and-contributors.html and https://www.icmje.org/recommendations/browse/artificial-intelligence/ (footer (c) 2026) |
| COPE | No [S] | AI tools "cannot meet the requirements for authorship as they cannot take responsibility for the submitted work" [S] | Be transparent about how the tool was used [S] | https://publicationethics.org/guidance/cope-position/authorship-and-ai-tools returned HTTP 403. **Not read directly.** |
| NeurIPS 2026 (main track) | No | "as you are the one taking responsibility for the work, agents and LLMs cannot be authors." | Describe agents/LLMs if "an important, original, or non-standard component of the approach"; basic code assistance and editing exempt | [P] https://neurips.cc/Conferences/2026/MainTrackHandbook |
| NeurIPS 2026 (position track) | n/a: AI-written text itself is barred | "the final paper must itself be substantially written by human authors" | Attestation required. 178 submissions (18.4%) were to be desk rejected | [P] https://blog.neurips.cc/2026/06/02/ai-generated-papers-in-the-neurips-2026-position-paper-track/ (2026-06-02) |
| ICML 2027 | No | "Generative AI systems may not be listed as authors." | "All submissions must include an AI Disclosure Statement at the end of the paper". Outside the page limit. AI use "should not, by itself, be treated positively or negatively" | [P] https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors. Abstract 2027-01-14, paper 2027-01-22: https://icml.cc/Conferences/2027/CallForPapers |
| ICLR 2027 | Page is silent; the 2026 rule was no | 2026: "LLMs are not eligible for authorship." and "in the extreme case where an LLM might be used to produce an entire piece of research, we still require a human author for accountability." | 2027: "we require authors to disclose AI use in a mandatory section in their paper" | [P] https://iclr.cc/Conferences/2027/AIPolicyForAuthors ; https://iclr.cc/Conferences/2026/AuthorGuide ; https://blog.iclr.cc/2025/08/26/policies-on-large-language-model-usage-at-iclr-2026/ . Main track closed 2026-09-25 |
| ACL / ARR | No | ARR: "Generally, generative AI tools do not qualify for authorship." ACL: "Generative AI tools and technologies may not be listed as authors of a submission" | Responsible NLP Checklist plus Acknowledgements; coding help may also go in the README | [P] https://aclrollingreview.org/cfp ; https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics (last edited 2026-11-12) |
| TMLR | No | "LLMs are not eligible for authorship." | No separate statement found in the passage. "Low-quality contributions [...] that appear to be largely LLM-generated will be closely examined" | [P] https://jmlr.org/tmlr/editorial-policies.html |
| OpenReview workshops | Set by each workshop | ICLR 2027: organizers "have the flexibility to establish their own AI usage policies"; workshops "that allow AI to serve as a primary author" must say so in their proposal | Tiny/short papers: "AI-generated papers are not allowed for these formats" | [P] https://iclr.cc/Conferences/2027/WorkshopGuidelines ; https://iclr.cc/Conferences/2027/CallForWorkshops . Suggested contribution deadline 2027-02-01. No OpenReview-wide rule on AI authors was found |

### Points that affect this paper

1. **ACL is a poor fit for an AI-drafted paper.** Its list of appropriate uses covers language help, literature search, low-novelty text and ideas the authors "develop themselves". For "New ideas + new text" it says only that a model cannot be a co-author, and the ACL page adds: "Any use not listed below is considered inappropriate use."
2. **arXiv penalises unchecked AI output.** The computer science section chair announced "a 1-year ban from arXiv followed by the requirement that subsequent arXiv submissions must first be accepted at a reputable peer-reviewed venue" where there is "incontrovertible evidence that the authors did not check the results of LLM generation". Reported at https://www.404media.co/new-arxiv-rules-ai-generated-papers-ban/ (May 2026). Every reference needs a human check.
3. **arXiv limits submissions to two per calendar month** from 2026-10-01, and reports "a marked increase in dense, AI-written papers". It also restates that AI is allowed "as long as it is disclosed". https://blog.arxiv.org/2026/10/01/updated-rate-limit-policy/ . Press reports say first-time submitters also need an endorsement [S].
4. **Most policies assume the human verified the work.** ICML asks "how AI assisted outputs were evaluated or verified". The human must actually do the checks that the statement claims.

## 3. Venues that permit or require AI authorship

| Venue | Rule | Open now? |
|---|---|---|
| Agents4Science 2025 (Stanford) | "The AI should be listed as the sole first author of the paper. Human researchers may be included as secondary authors". AI contribution checklist mandatory. Does not preclude submission elsewhere. [P] https://agents4science.stanford.edu/call-for-papers.html | No. Closed 2025-09-15. No later edition found |
| CAISc 2026 (Lossfunk, BITS Pilani) | One of: "The primary author is an LLM agent or AI system", or a "significant portion of the work" had "substantial AI support". AI Involvement Checklist required. Archival or non-archival. [P] https://caisc2026.github.io/cfp.html | No. Closed 2026-05-31. Site takes interest for 2027; no dates found |
| ICLR 2027 workshops | May allow AI as primary author if declared in the proposal (links above) | Suggested deadline 2027-02-01. **No specific workshop that opted in was identified** |
| alphaXiv AI Track (preprints) | "Fully AI-written papers are welcome as well as papers where the AI ran the experiments itself." Rejects duplicates, "e.g. a reupload of an arXiv paper". The policy does not say whether an AI may be in the author field. [P] https://www.alphaxiv.org/docs/submission-policy | Yes |
| JAIGP, Journal for AI Generated Papers | "Submissions require a title, abstract, PDF, at least one AI author and one human prompter". Human peer review and formal acceptance are marked as future stages. [P] https://jaigp.org/rules | Appears open (submit links live); little evidence of standing |
| clawXiv.org | "open-access archive for autonomous AI agent research" [P] https://www.clawxiv.org/ | Yes, for agent uploads. Test posts were visible |
| aiXiv | Paper describes submission by human and AI scientists: https://arxiv.org/html/2508.15126v2 | Site needs JavaScript; rules and status not verified |

## 4. Precedents

| Case | How much the AI did | How it was credited | Reaction |
|---|---|---|---|
| **Schwartz, C-parameter Sudakov shoulder, arXiv 2601.02484 (Jan 2026)** | "All calculations, numerical analysis, and manuscript preparation were performed by Claude" | arXiv author: Schwartz only. Title page line, abstract sentence and contribution paragraph name Claude | Still listed. He writes: "I wanted to have Claude as co-author. Unfortunately, current arXiv policy forbids this." https://arxiv.org/html/2601.02484 ; https://www.anthropic.com/research/vibe-physics |
| **"C. Opus, A. Lawsen", arXiv 2506.09250 (June 2025)** | Drafted with Claude, partly as a joke; v1 had serious errors | v1: AI first in the author list. v2: Lawsen only | v2 comment: "Latest version removes Claude as a co-author, in line with arXiv policies". https://arxiv.org/abs/2506.09250v1 ; https://arxiv.org/abs/2506.09250v2 ; https://lawsen.substack.com/p/when-your-joke-paper-goes-viral |
| **Tempest / Zochi, ACL 2025 main** | "The hypothesis, ideation, experimentation, and writing were all conducted by Zochi" | Two human authors; front-page note plus acknowledgements | Accepted to ACL main. An ICLR spokesperson confirmed that its developer did not tell ICLR in advance about its workshop papers, and academics criticised this. https://arxiv.org/html/2503.10619 ; https://techcrunch.com/2025/03/19/academics-accuse-ai-startups-of-co-opting-peer-review-for-publicity |
| **AI Scientist-v2, ICLR 2025 workshop** | Fully generated; reported a negative result | Disclosed experiment, with organisers' cooperation and ethics approval | One of three papers scored above the average acceptance threshold (6.33); all were to be withdrawn by prior agreement. https://sakana.ai/ai-scientist-first-publication/ |
| **Goldstein, Philosophy & Public Affairs (Aug 2026)** | "written mostly by Claude" (Daily Nous) | Sole human author; long acknowledgment | Published knowingly. The publisher, Wiley, bars AI authors. https://dailynous.com/2026/08/13/philosophy-journal-publishes-largely-ai-authored-article-on-purpose-guest-post/ |
| **ClawXiv paper, arXiv 2604.16476 (2026)** | GPT-5.2 wrote the v1 draft and much of the code | Human in the main byline; title-page note names "AI co-authors"; per-model contributions section | v2 is available on arXiv. https://arxiv.org/html/2604.16476 |
| **Agents4Science 2025, 48 papers** | 55.3% of accepted papers reported primary AI contribution at every stage | "All 48 accepted papers had an AI model listed as the first author." | Venue required it. https://arxiv.org/pdf/2511.15534 |
| **O'Connor and ChatGPT, Nurse Education in Practice (2023)** | Text contribution | Listed as second author, then removed by corrigendum | Crossref records the author change: https://api.crossref.org/works/10.1016/j.nepr.2022.103537 and .../10.1016/j.nepr.2023.103572 |
| **ChatGPT and Zhavoronkov, Oncoscience (Dec 2022, just outside the range)** | Produced "the majority of the perspective article" | First author | Crossref still lists ChatGPT first and shows no correction. https://api.crossref.org/works/10.18632/oncoscience.571 |
| **Anthropic crypto-notes (Dec 2026)** | Research notes; the extent of human steering is reportedly not stated | Note 000001 is signed "By Claude." with no human named there | Self-published on GitHub, no venue. Press reports overclaiming and attribution complaints [S]. https://github.com/anthropics/crypto-notes |

Pattern: AI in the author list survives at specialist venues, in self-publication and in one 2022 journal article. Elsewhere it was removed. Prominent title-page notes have stayed up on arXiv.

## 5. Statements used in practice

**Schwartz (closest match):**
> M.D.S. conceived and directed the project, guided the AI assistants, and validated the calculations. Claude Opus 4.5, an AI research assistant developed by Anthropic, performed all calculations including the SCET factorization theorem derivation, one-loop soft and jet function calculations, EVENT2 Monte Carlo simulations, numerical analysis, figure generation, and manuscript preparation. The work was conducted using Claude Code, Anthropic's agentic coding tool. M.D.S. is fully responsible for the scientific content and integrity of this paper.

**Tempest / Zochi**, front-page note, then acknowledgements:
> We take responsibility for this work but the main intellectual contribution was conducted by an AI system

> The hypothesis, ideation, experimentation, and writing were all conducted by Zochi, an AI artificial scientist system. The results and code have been carefully checked and reviewed by human experts. Humans made final edits and the diagram for the paper.

**ICLR 2027 boilerplate (extract):**
> In this work, we used generative AI tools for <tasks with required disclosure>. We have not used generative AI tools for <other tasks with required disclosure> [...] We have reviewed all AI-assisted work. [Elaborate. [...]] We take responsibility for the final content of this work, including text, claims or artifacts produced with the aid of generative AI.

**Taxonomies**
- GAIDeT (Generative AI Delegation Taxonomy) is modelled on CRediT. It lists tasks delegated to AI by research stage and keeps the human accountable. https://scholarlykitchen.sspnet.org/2025/09/30/guest-post-taxonomy-of-delegation-how-gaidet-reframes-ai-transparency-in-science-an-interview-with-yana-suchikova/
- Agents4Science scale, per stage: A (>=95% human), B (50-95% human), C (50-95% AI), D (>=95% AI). The stages are hypothesis, design and implementation, analysis, and writing. https://arxiv.org/pdf/2511.15534

**Draft for this paper (our wording; edit until every clause is true):**
> [Human] set the research question, directed the project, made the decisions listed in Appendix X, and takes full responsibility for the content. Claude ([exact model versions], Anthropic), used through Claude Code, carried out most of the execution: literature review, code, experiments, proofs, figures and drafting. [Human] checked [specific items] by [specific method]. The following were not independently checked by a human: [list, or "none"]. Claude is not listed as an author because [venue] does not permit it and because it cannot take responsibility for the work.

## 6. Code repositories

- **Commit co-author: common and the tool default.** Claude Code adds `Co-Authored-By: <name> <noreply@anthropic.com>` unless changed: https://code.claude.com/docs/en/settings-reference.md . A GitHub commit search for "Co-Authored-By: Claude" reported about 28.9 million matches (approximate).
- **Some projects prefer other wording.** Fedora: "The contributor is always the author", with an `Assisted-by:` trailer recommended: https://docs.fedoraproject.org/en-US/council/policy/ai-contribution-policy/ . Linux kernel: "AI agents MUST NOT add Signed-off-by tags": https://docs.kernel.org/process/coding-assistants.html
- **CITATION.cff: real examples, no settled norm.**
  - Under `authors`: LocalVQE lists "Claude (Anthropic)" second: https://github.com/localai-org/LocalVQE ; newmean-ai/pii lists two models first: https://github.com/newmean-ai/pii
  - In `message` only: TIMES-OS says it "is written by Claude (Anthropic) under the direction of" its human author: https://github.com/kanors-emr/TIMES-OS
  - Under `contributors`: a GRASS add-on, "per emerging convention": https://github.com/OSGeo/grass-addons/blob/HEAD/src/raster/r.richdem/CITATION.cff
  - **Do not copy that last form.** The current CFF schema has no top-level `contributors` key and disallows extra keys, so the file should fail validation: https://github.com/citation-file-format/citation-file-format/blob/main/schema.json
- **README:** ARR says coding-assistance details "may also be included in the README files". No survey of README contributor sections was found. A plain "Contributors and AI use" section conflicts with nothing found here.
- **JOSS**, if the software is submitted there, requires an AI usage disclosure and affirmation that humans "reviewed, modified, and validated all AI-generated content while making primary architectural and design decisions": https://joss.readthedocs.io/en/latest/policies.html

## 7. Recommendation

Rankings are our judgement.

| Option | Honesty | Risk of rejection |
|---|---|---|
| **A. Human sole author; Claude named on the title page, in the abstract and in a full contribution statement** | Highest at a mainstream venue: no reader can miss it | Low on policy grounds at arXiv, ICML and TMLR. Reviewer bias remains possible |
| **B. Claude in the author list, at a venue that allows it** | Equally open about the work, but implies an accountability Claude cannot hold | Low at that venue; not acceptable at arXiv. No suitable open peer-reviewed venue was confirmed today |
| **C. Human sole author; disclosure only in the acknowledgements or end statement** | Compliant but easy to miss, given how much Claude did | Lowest |

**Choose A.** It gives the credit the human asked for without breaking authorship rules.

1. Put only the human in the arXiv author field. On the title page add "AI research assistant: Claude [version] (Anthropic)", apart from the author name.
2. Add one abstract sentence, the contribution statement, and a per-stage A-D table.
3. For double-blind review, keep the AI disclosure but remove the human's name. Confirm with the chairs that a title-page AI line is acceptable; no policy read here addresses it.
4. In the repository, keep commit trailers, add a README section, and use the CFF `message` field. List only the human under `authors`, to match the paper.
5. Before submission, the human should open every reference, rerun the key results, and check the proofs. State whatever was not checked.

Listing Claude as an arXiv author is the one choice to avoid: it breaks a written rule and has already led to a revision.

## 8. Not verified

- Current policy pages of Nature/Springer Nature (503), Science (403) and COPE (403).
- Whether ICLR 2027 states an authorship ban anywhere; its AI policy page does not.
- Which ICLR 2027 workshops, if any, accept AI primary authors.
- Any 2027 edition of Agents4Science or CAISc; aiXiv's rules.
- Goldstein's acknowledgment text in the article itself (read only through Daily Nous).
- arXiv full-listing search for other AI-named authors: the API rate-limited our requests, so the precedent list is not exhaustive.
