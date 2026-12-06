# Source of the six abstracts

Each abstract is the text of the paper's own abstract, copied from the PDF
(`pdftotext -raw`, first two pages) with line breaks joined and end-of-line
hyphenation removed. Nothing else was changed. The cleaned text was checked
to occur in the PDF text (ignoring whitespace and hyphens).

| File | Paper | Version used |
|---|---|---|
| `abstracts/pair1_a.txt` | Shojaee et al., *The Illusion of Thinking* | arXiv:2506.06941v3 (20 Nov 2025) |
| `abstracts/pair1_b.txt` | Lawsen, *The Illusion of the Illusion of Thinking* | arXiv:2506.09250v2 (16 Jun 2025) |
| `abstracts/pair2_a.txt` | Peng et al., *The Impact of AI on Developer Productivity: Evidence from GitHub Copilot* | arXiv:2302.06590v1 (13 Feb 2023) |
| `abstracts/pair2_b.txt` | Becker et al., *Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity* | arXiv:2507.09089v2 (25 Jul 2025) |
| `abstracts/pair3_a.txt` | Li et al., *Retrieval Augmented Generation or Long-Context LLMs?* | arXiv:2407.16833v2 (17 Oct 2024) |
| `abstracts/pair3_b.txt` | Yu et al., *In Defense of RAG in the Era of Long-Context Language Models* | arXiv:2409.01666v1 (3 Sep 2024) |

The gold labels in `../gold/` quote the full papers (not only the abstracts) and
give the section each quote comes from. Every quote was checked against the PDF text.
