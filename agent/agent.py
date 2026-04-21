"""
Super Agentic Compliance Orchestrator.
This is the "brain" — it dynamically decides which tools to invoke
and performs MULTI-PASS analysis with SELF-CRITIQUE and CROSS-REFERENCING.

Agent Workflow:
  Pass 1: Quick scan all sections
  Pass 2: Deep dive on flagged sections (score < 70)
  Pass 3: Self-critique on high-severity findings
  Pass 4: Cross-reference consistency check
  Pass 5: Generate final report
"""

import logging
from typing import List, Dict, Any
from models.schemas import DocumentSection, SectionResult, ComplianceReport
from agent.tools import AgentTools

logger = logging.getLogger(__name__)


class ComplianceAgent:
    """
    Super Agentic AI orchestrator for regulatory compliance validation.

    Unlike simple RAG, this agent:
    1. Makes dynamic decisions about what to check
    2. Performs multi-pass analysis (quick scan → deep dive)
    3. Self-critiques its own findings to remove false positives
    4. Cross-references sections for consistency
    5. Adapts retrieval strategy based on section complexity
    6. Retries ambiguous results with expanded context
    """

    # Thresholds for agentic decisions
    DEEP_DIVE_THRESHOLD = 70     # Sections scoring below this get a second pass
    CRITIQUE_THRESHOLD = 60      # Sections scoring below this get self-critique
    MIN_SECTION_LENGTH = 50      # Minimum chars to analyze

    def __init__(self):
        self.tools = AgentTools()

    async def run_compliance_check(
        self,
        sections: List[DocumentSection],
        filename: str,
        target_region: str = "Global (ICH)"
    ) -> Dict[str, Any]:
        """
        Execute the full super agentic compliance check workflow.

        5-PASS WORKFLOW:
        ┌──────────────────────────────────────────────┐
        │ Pass 1: QUICK SCAN — analyze all sections    │
        │ Pass 2: DEEP DIVE — re-analyze flagged ones  │
        │ Pass 3: SELF-CRITIQUE — verify high-severity │
        │ Pass 4: CROSS-REFERENCE — consistency check  │
        │ Pass 5: REPORT — aggregate & summarize       │
        └──────────────────────────────────────────────┘

        Args:
            sections: Parsed document sections to validate.
            filename: Name of the submission file.

        Returns:
            Complete compliance report as a dictionary.
        """
        logger.info(
            f"🤖 [AGENT] ═══════════════════════════════════════════"
        )
        logger.info(
            f"🤖 [AGENT] Starting SUPER AGENTIC compliance check"
        )
        logger.info(
            f"🤖 [AGENT] File: '{filename}' | Region: '{target_region}' | Sections: {len(sections)}"
        )
        logger.info(
            f"🤖 [AGENT] ═══════════════════════════════════════════"
        )

        # ════════════════════════════════════════════
        # PASS 1: QUICK SCAN
        # ════════════════════════════════════════════
        logger.info(f"🤖 [AGENT] ── PASS 1: QUICK SCAN ──")
        section_results: List[SectionResult] = []

        for i, section in enumerate(sections):
            logger.info(
                f"🤖 [AGENT] Scanning {i + 1}/{len(sections)}: '{section.title}'"
            )

            # ── DECIDE: Skip or analyze? ──
            if self._should_skip_section(section):
                logger.info(f"🤖 [AGENT] SKIP: '{section.title}' (irrelevant)")
                continue

            # ── RETRIEVE: Get relevant rules ──
            n_results = self._decide_retrieval_count(section)
            rules = self.tools.retrieve_rules(
                section.content, 
                n_results=n_results, 
                target_region=target_region
            )

            if rules:
                logger.info(
                    f"🤖 [AGENT] RETRIEVED: {len(rules)} rules "
                    f"(top: {rules[0].similarity_score:.0%})"
                )

            # ── ANALYZE: Quick scan ──
            result = await self.tools.analyze_section(
                section_title=section.title,
                section_content=section.content,
                rules=rules
            )

            section_results.append(result)

        if not section_results:
            logger.warning("🤖 [AGENT] No sections to analyze!")
            return await self.tools.generate_report([], filename, analysis_depth="none")

        # ════════════════════════════════════════════
        # PASS 2: DEEP DIVE on flagged sections
        # ════════════════════════════════════════════
        flagged_indices = [
            i for i, r in enumerate(section_results)
            if r.compliance_score < self.DEEP_DIVE_THRESHOLD
        ]

        if flagged_indices:
            logger.info(
                f"🤖 [AGENT] ── PASS 2: DEEP DIVE ── "
                f"({len(flagged_indices)} sections flagged)"
            )

            for idx in flagged_indices:
                result = section_results[idx]
                # Find the matching original section
                matching_section = self._find_section_by_title(
                    sections, result.section
                )
                if not matching_section:
                    continue

                logger.info(
                    f"🤖 [AGENT] Deep diving: '{result.section}' "
                    f"(score: {result.compliance_score})"
                )

                # Retrieve MORE rules for deeper context
                expanded_rules = self.tools.retrieve_rules(
                    matching_section.content,
                    n_results=self._decide_retrieval_count(matching_section) + 5,
                    target_region=target_region
                )

                # Run deep analysis
                deep_result = await self.tools.deep_analyze_section(
                    section_title=result.section,
                    section_content=matching_section.content,
                    initial_result=result,
                    expanded_rules=expanded_rules
                )

                # Replace with deep analysis result
                section_results[idx] = deep_result
                logger.info(
                    f"🤖 [AGENT] Deep dive complete: score "
                    f"{result.compliance_score} → {deep_result.compliance_score}"
                )
        else:
            logger.info(
                "🤖 [AGENT] ── PASS 2: SKIPPED ── (no sections below threshold)"
            )

        # ════════════════════════════════════════════
        # PASS 3: SELF-CRITIQUE on critical findings
        # ════════════════════════════════════════════
        critical_indices = [
            i for i, r in enumerate(section_results)
            if r.compliance_score < self.CRITIQUE_THRESHOLD
            or any(issue.severity == "high" for issue in r.issues)
        ]

        if critical_indices:
            logger.info(
                f"🤖 [AGENT] ── PASS 3: SELF-CRITIQUE ── "
                f"({len(critical_indices)} sections to verify)"
            )

            for idx in critical_indices:
                result = section_results[idx]
                matching_section = self._find_section_by_title(
                    sections, result.section
                )
                if not matching_section:
                    continue

                logger.info(
                    f"🤖 [AGENT] Self-critiquing: '{result.section}'"
                )

                # Get rules for verification
                rules = self.tools.retrieve_rules(
                    matching_section.content, 
                    n_results=5,
                    target_region=target_region
                )

                # Self-critique
                verified_result = await self.tools.self_critique(
                    section_title=result.section,
                    section_content=matching_section.content,
                    analysis_result=result,
                    rules=rules
                )

                section_results[idx] = verified_result
                logger.info(
                    f"🤖 [AGENT] Critique done: score "
                    f"{result.compliance_score} → {verified_result.compliance_score}"
                )
        else:
            logger.info(
                "🤖 [AGENT] ── PASS 3: SKIPPED ── (no critical findings to verify)"
            )

        # ════════════════════════════════════════════
        # PASS 4: CROSS-REFERENCE CHECK
        # ════════════════════════════════════════════
        cross_ref_results = None
        if len(section_results) >= 2:
            logger.info(f"🤖 [AGENT] ── PASS 4: CROSS-REFERENCE CHECK ──")

            cross_ref_results = await self.tools.cross_reference_check(
                section_results
            )

            xr_issues = cross_ref_results.get("cross_reference_issues", [])
            missing = cross_ref_results.get("missing_sections", [])

            if xr_issues or missing:
                logger.info(
                    f"🤖 [AGENT] Cross-ref found: {len(xr_issues)} issues, "
                    f"{len(missing)} missing sections"
                )
            else:
                logger.info(
                    "🤖 [AGENT] Cross-ref: No consistency issues found ✓"
                )
        else:
            logger.info(
                "🤖 [AGENT] ── PASS 4: SKIPPED ── (need ≥2 sections)"
            )

        # ════════════════════════════════════════════
        # PASS 5: GENERATE FINAL REPORT
        # ════════════════════════════════════════════
        depth = "super_agentic"
        if flagged_indices:
            depth = "super_agentic_with_deep_dive"
        if critical_indices:
            depth = "super_agentic_full_verification"

        logger.info(f"🤖 [AGENT] ── PASS 5: GENERATING REPORT ──")

        report = await self.tools.generate_report(
            section_results=section_results,
            filename=filename,
            cross_ref_results=cross_ref_results,
            analysis_depth=depth
        )

        logger.info(
            f"🤖 [AGENT] ═══════════════════════════════════════════"
        )
        logger.info(
            f"🤖 [AGENT] COMPLETE | Score: {report['compliance_score']}/100 | "
            f"Depth: {depth}"
        )
        logger.info(
            f"🤖 [AGENT] ═══════════════════════════════════════════"
        )

        return report

    # ──────────────────────────────────────────────
    # Agent Decision Methods
    # ──────────────────────────────────────────────

    def _should_skip_section(self, section: DocumentSection) -> bool:
        """Agent decides whether a section should be analyzed or skipped."""
        if len(section.content.strip()) < self.MIN_SECTION_LENGTH:
            return True

        skip_titles = [
            "table of contents", "toc", "page", "index",
            "list of tables", "list of figures", "blank page",
            "untitled section"
        ]
        if section.title.lower().strip() in skip_titles:
            return True

        return False

    def _decide_retrieval_count(self, section: DocumentSection) -> int:
        """Agent decides how many rules to retrieve based on section complexity."""
        content_length = len(section.content)

        if content_length > 2000:
            return 7
        elif content_length > 1000:
            return 5
        else:
            return 3

    @staticmethod
    def _find_section_by_title(
        sections: List[DocumentSection],
        title: str
    ) -> DocumentSection:
        """Find a section by its title for re-analysis passes."""
        for section in sections:
            if section.title == title:
                return section
        return None
