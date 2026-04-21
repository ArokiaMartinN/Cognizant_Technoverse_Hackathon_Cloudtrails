"""
Super Agentic Tools.
Each tool is a callable that the agent uses. Includes:
- retrieve_rules: Semantic search for compliance rules
- analyze_section: Quick-pass LLM analysis
- deep_analyze_section: Second-pass deep dive on flagged sections
- self_critique: Agent verifies its own findings
- cross_reference_check: Consistency check across all sections
- generate_report: Final report aggregation
"""

import json
import re
import logging
from typing import List, Dict, Any, Optional
from services.vector_db import VectorDBService
from services.llm import llm_service
from agent.prompts import (
    ANALYZE_SECTION_PROMPT,
    DEEP_ANALYSIS_PROMPT,
    SELF_CRITIQUE_PROMPT,
    CROSS_REFERENCE_PROMPT,
    AGENT_SYSTEM_PROMPT
)
from models.schemas import RetrievedRule, SectionResult, ComplianceIssue
from utils.config import settings

logger = logging.getLogger(__name__)


class AgentTools:
    """
    Super Agentic tools for compliance validation.
    The agent orchestrates these tools dynamically with
    multi-pass analysis and self-verification.
    """

    def __init__(self):
        self.vector_db = VectorDBService()

    # ──────────────────────────────────────────────
    # TOOL 1: Retrieve Rules
    # ──────────────────────────────────────────────

    def retrieve_rules(self, text: str, n_results: int = None, target_region: str = None) -> List[RetrievedRule]:
        """
        Retrieve relevant compliance rules from the vector knowledge base.

        Args:
            text: The document section text to find matching rules for.
            n_results: Number of rules to retrieve.
            target_region: The region to filter rules by (e.g., USA, EU).

        Returns:
            List of RetrievedRule objects ranked by relevance.
        """
        logger.info(f"[TOOL: retrieve_rules] Searching for rules matching (Region: {target_region}): {text[:80]}...")

        rules = self.vector_db.query(text, n_results=n_results, target_region=target_region)

        # Filter out very low similarity results
        relevant_rules = [r for r in rules if r.similarity_score > 0.3]

        logger.info(
            f"[TOOL: retrieve_rules] Found {len(relevant_rules)} relevant rules "
            f"(filtered from {len(rules)} total)"
        )

        return relevant_rules

    # ──────────────────────────────────────────────
    # TOOL 2: Analyze Section (Pass 1 — Quick Scan)
    # ──────────────────────────────────────────────

    async def analyze_section(
        self,
        section_title: str,
        section_content: str,
        rules: List[RetrievedRule]
    ) -> SectionResult:
        """
        First-pass analysis of a document section against rules.

        Args:
            section_title: Title/heading of the section.
            section_content: Full text content of the section.
            rules: List of relevant compliance rules.

        Returns:
            SectionResult with issues, suggestions, and compliance score.
        """
        logger.info(f"[TOOL: analyze_section] Pass 1 (Quick Scan): {section_title}")

        rules_text = self._format_rules(rules)

        prompt = ANALYZE_SECTION_PROMPT.format(
            section_title=section_title,
            section_content=section_content[:3000],
            rules_text=rules_text
        )

        raw_response = await self._call_llm_with_retry(prompt)
        result = self._parse_llm_response(raw_response, section_title)

        logger.info(
            f"[TOOL: analyze_section] Pass 1 Result for '{section_title}': "
            f"compliant={result.is_compliant}, score={result.compliance_score}, "
            f"issues={len(result.issues)}"
        )

        return result

    # ──────────────────────────────────────────────
    # TOOL 3: Deep Analyze Section (Pass 2 — Deep Dive)
    # ──────────────────────────────────────────────

    async def deep_analyze_section(
        self,
        section_title: str,
        section_content: str,
        initial_result: SectionResult,
        expanded_rules: List[RetrievedRule]
    ) -> SectionResult:
        """
        Second-pass deep analysis on sections flagged during Pass 1.
        Uses more rules and a deeper prompt template.

        Args:
            section_title: Title of the section.
            section_content: Full text content.
            initial_result: Results from Pass 1.
            expanded_rules: More rules retrieved for deeper context.

        Returns:
            Updated SectionResult after deep analysis.
        """
        logger.info(f"[TOOL: deep_analyze] Pass 2 (Deep Dive): {section_title}")

        rules_text = self._format_rules(expanded_rules)
        initial_issues = "\n".join(
            f"- [{i.severity.upper()}] {i.type}: {i.description}"
            for i in initial_result.issues
        ) or "None found in first pass."

        prompt = DEEP_ANALYSIS_PROMPT.format(
            section_title=section_title,
            section_content=section_content[:4000],
            initial_score=initial_result.compliance_score,
            initial_issues=initial_issues,
            rules_text=rules_text
        )

        raw_response = await self._call_llm_with_retry(prompt)
        result = self._parse_llm_response(raw_response, section_title)

        logger.info(
            f"[TOOL: deep_analyze] Pass 2 Result for '{section_title}': "
            f"score={result.compliance_score} (was {initial_result.compliance_score}), "
            f"issues={len(result.issues)}"
        )

        return result

    # ──────────────────────────────────────────────
    # TOOL 4: Self-Critique (Verification Pass)
    # ──────────────────────────────────────────────

    async def self_critique(
        self,
        section_title: str,
        section_content: str,
        analysis_result: SectionResult,
        rules: List[RetrievedRule]
    ) -> SectionResult:
        """
        Agent reviews and verifies its own analysis results.
        Removes false positives, catches missed issues, recalibrates score.

        Args:
            section_title: Title of the section.
            section_content: Original section content.
            analysis_result: The analysis to verify.
            rules: Compliance rules for reference.

        Returns:
            Verified and corrected SectionResult.
        """
        logger.info(f"[TOOL: self_critique] Verifying analysis for: {section_title}")

        issues_text = "\n".join(
            f"- [{i.severity.upper()}] {i.type}: {i.description}"
            for i in analysis_result.issues
        ) or "No issues found."

        suggestions_text = "\n".join(
            f"- {s}" for s in analysis_result.suggestions
        ) or "No suggestions."

        rules_text = self._format_rules(rules)

        prompt = SELF_CRITIQUE_PROMPT.format(
            section_title=section_title,
            compliance_score=analysis_result.compliance_score,
            issues_text=issues_text,
            suggestions_text=suggestions_text,
            section_content=section_content[:2000],
            rules_text=rules_text
        )

        raw_response = await self._call_llm_with_retry(prompt)

        try:
            json_str = self._extract_json(raw_response)
            critique = json.loads(json_str)

            # Apply critique adjustments
            adjusted_score = critique.get("adjusted_score", analysis_result.compliance_score)
            reviewer_notes = critique.get("reviewer_notes", "")

            # Remove false positives
            false_positives = set(critique.get("false_positives_removed", []))
            verified_issues = [
                i for i in analysis_result.issues
                if i.description not in false_positives
            ]

            # Add newly found issues
            for new_issue in critique.get("new_issues_found", []):
                try:
                    verified_issues.append(ComplianceIssue(
                        type=new_issue.get("type", "inconsistent"),
                        description=new_issue.get("description", ""),
                        severity=new_issue.get("severity", "medium")
                    ))
                except Exception:
                    continue

            # Apply severity adjustments
            for adj in critique.get("severity_adjustments", []):
                logger.info(f"[TOOL: self_critique] Severity adjustment: {adj}")

            verified_result = SectionResult(
                section=section_title,
                section_summary=analysis_result.section_summary + (
                    f" [Verified: {reviewer_notes}]" if reviewer_notes else " [Verified ✓]"
                ),
                is_compliant=len(verified_issues) == 0 or adjusted_score >= 80,
                issues=verified_issues,
                suggestions=analysis_result.suggestions,
                compliance_score=max(0, min(100, adjusted_score))
            )

            logger.info(
                f"[TOOL: self_critique] Verified '{section_title}': "
                f"score {analysis_result.compliance_score} → {adjusted_score}, "
                f"issues {len(analysis_result.issues)} → {len(verified_issues)}"
            )

            return verified_result

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"[TOOL: self_critique] Parse failed, keeping original: {e}")
            return analysis_result

    # ──────────────────────────────────────────────
    # TOOL 5: Cross-Reference Check
    # ──────────────────────────────────────────────

    async def cross_reference_check(
        self,
        section_results: List[SectionResult]
    ) -> Dict[str, Any]:
        """
        Check consistency and cross-references across all analyzed sections.
        Looks for contradictions, missing references, and structural issues.

        Args:
            section_results: All section analysis results.

        Returns:
            Dictionary with cross-reference findings.
        """
        logger.info(
            f"[TOOL: cross_reference] Checking {len(section_results)} sections for consistency"
        )

        sections_summary = "\n".join(
            f"- **{r.section}** (Score: {r.compliance_score}, "
            f"Compliant: {r.is_compliant}, Issues: {len(r.issues)})\n"
            f"  Summary: {r.section_summary}"
            for r in section_results
        )

        prompt = CROSS_REFERENCE_PROMPT.format(sections_summary=sections_summary)

        raw_response = await self._call_llm_with_retry(prompt)

        try:
            json_str = self._extract_json(raw_response)
            cross_ref = json.loads(json_str)

            logger.info(
                f"[TOOL: cross_reference] Found {len(cross_ref.get('cross_reference_issues', []))} "
                f"cross-reference issues, {len(cross_ref.get('missing_sections', []))} missing sections"
            )

            return cross_ref

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"[TOOL: cross_reference] Parse failed: {e}")
            return {
                "cross_reference_issues": [],
                "structural_assessment": "Cross-reference analysis could not be completed.",
                "missing_sections": [],
                "consistency_score": 50
            }

    # ──────────────────────────────────────────────
    # TOOL 6: Generate Report
    # ──────────────────────────────────────────────

    async def generate_report(
        self,
        section_results: List[SectionResult],
        filename: str,
        cross_ref_results: Optional[Dict[str, Any]] = None,
        analysis_depth: str = "standard"
    ) -> Dict[str, Any]:
        """
        Aggregate section results into a final compliance report.

        Args:
            section_results: List of analyzed section results.
            filename: Name of the submission file.
            cross_ref_results: Cross-reference findings (optional).
            analysis_depth: Depth of analysis performed.

        Returns:
            Complete compliance report dictionary.
        """
        logger.info(f"[TOOL: generate_report] Aggregating {len(section_results)} sections")

        # Calculate overall score
        if section_results:
            total_score = sum(s.compliance_score for s in section_results)
            avg_score = round(total_score / len(section_results), 1)
        else:
            avg_score = 0

        compliant_count = sum(1 for s in section_results if s.is_compliant)
        non_compliant_count = len(section_results) - compliant_count

        # Factor in cross-reference score if available
        if cross_ref_results:
            cross_ref_score = cross_ref_results.get("consistency_score", 100)
            # Blend: 80% section scores + 20% cross-reference score
            final_score = round(avg_score * 0.8 + cross_ref_score * 0.2, 1)
        else:
            final_score = avg_score

        # Generate executive summary
        summary = await self._generate_executive_summary(
            section_results, compliant_count, non_compliant_count,
            final_score, cross_ref_results, analysis_depth
        )

        report = {
            "filename": filename,
            "total_sections": len(section_results),
            "compliance_score": final_score,
            "summary": summary,
            "analysis_depth": analysis_depth,
            "sections": [s.model_dump() for s in section_results]
        }

        # Add cross-reference results if available
        if cross_ref_results:
            report["cross_reference"] = cross_ref_results

        logger.info(
            f"[TOOL: generate_report] Report complete. "
            f"Score: {final_score}, Depth: {analysis_depth}"
        )

        return report

    # ──────────────────────────────────────────────
    # Private Helper Methods
    # ──────────────────────────────────────────────

    def _format_rules(self, rules: List[RetrievedRule]) -> str:
        """Format retrieved rules into a readable string for the LLM prompt."""
        if not rules:
            return (
                "No specific compliance rules found in the knowledge base for this section. "
                "Use your general regulatory knowledge to assess compliance."
            )

        formatted = []
        for i, rule in enumerate(rules, 1):
            formatted.append(
                f"Rule {i} (Source: {rule.source}, Relevance: {rule.similarity_score:.0%}):\n"
                f"{rule.text}"
            )
        return "\n\n".join(formatted)

    async def _call_llm_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """Call the LLM with retry logic for invalid responses."""
        last_error = None

        for attempt in range(max_retries):
            try:
                response = await llm_service.generate(
                    prompt=prompt,
                    system_prompt=AGENT_SYSTEM_PROMPT
                )
                if "{" in response and "}" in response:
                    return response
                else:
                    logger.warning(
                        f"LLM response (attempt {attempt + 1}) did not contain JSON. Retrying..."
                    )
                    last_error = "Response did not contain valid JSON"
            except Exception as e:
                logger.error(f"LLM call failed (attempt {attempt + 1}): {e}")
                last_error = str(e)

        logger.error(f"All {max_retries} LLM attempts failed: {last_error}")
        return json.dumps({
            "section_summary": "Analysis could not be completed due to LLM unavailability.",
            "is_compliant": False,
            "issues": [{
                "type": "inconsistent",
                "description": f"Automated analysis failed: {last_error}. Manual review required.",
                "severity": "high"
            }],
            "suggestions": ["Manually review this section against compliance rules."],
            "compliance_score": 0
        })

    def _parse_llm_response(self, raw_response: str, section_title: str) -> SectionResult:
        """Parse and validate the LLM's JSON response into a SectionResult."""
        try:
            json_str = self._extract_json(raw_response)
            data = json.loads(json_str)

            issues = []
            for issue_data in data.get("issues", []):
                try:
                    issues.append(ComplianceIssue(
                        type=issue_data.get("type", "inconsistent"),
                        description=issue_data.get("description", "No description provided"),
                        severity=issue_data.get("severity", "medium")
                    ))
                except Exception:
                    continue

            return SectionResult(
                section=section_title,
                section_summary=data.get("section_summary", ""),
                is_compliant=data.get("is_compliant", len(issues) == 0),
                issues=issues,
                suggestions=data.get("suggestions", []),
                compliance_score=max(0, min(100, data.get("compliance_score", 50)))
            )

        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning(f"Failed to parse LLM response for '{section_title}': {e}")
            return SectionResult(
                section=section_title,
                section_summary="Parse error during analysis.",
                is_compliant=False,
                issues=[ComplianceIssue(
                    type="inconsistent",
                    description="LLM response could not be parsed. Manual review recommended.",
                    severity="medium"
                )],
                suggestions=["Re-run the compliance check or review this section manually."],
                compliance_score=50
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON object from text that may contain markdown or extra content."""
        code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1)

        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            return json_match.group(0)

        return text

    async def _generate_executive_summary(
        self,
        results: List[SectionResult],
        compliant_count: int,
        non_compliant_count: int,
        avg_score: float,
        cross_ref_results: Optional[Dict[str, Any]] = None,
        analysis_depth: str = "standard"
    ) -> str:
        """Generate an executive summary using the LLM."""
        from agent.prompts import GENERATE_REPORT_PROMPT

        section_summaries = []
        for r in results:
            status = "✅ Compliant" if r.is_compliant else "❌ Non-compliant"
            issue_count = len(r.issues)
            section_summaries.append(
                f"- {r.section}: {status} (Score: {r.compliance_score}, Issues: {issue_count})"
            )

        cross_ref_summary = "No cross-reference analysis performed."
        if cross_ref_results:
            xr_issues = cross_ref_results.get("cross_reference_issues", [])
            missing = cross_ref_results.get("missing_sections", [])
            cross_ref_summary = (
                f"Cross-reference check found {len(xr_issues)} consistency issues "
                f"and {len(missing)} potentially missing sections."
            )

        prompt = GENERATE_REPORT_PROMPT.format(
            section_results="\n".join(section_summaries),
            total_sections=len(results),
            compliant_count=compliant_count,
            non_compliant_count=non_compliant_count,
            avg_score=avg_score,
            analysis_depth=analysis_depth,
            cross_ref_summary=cross_ref_summary
        )

        try:
            summary = await llm_service.generate(
                prompt=prompt,
                system_prompt="You are a regulatory compliance report writer. Be concise and professional."
            )
            return summary.strip()
        except Exception as e:
            logger.error(f"Failed to generate executive summary: {e}")
            return (
                f"Compliance analysis complete ({analysis_depth} mode). "
                f"{compliant_count}/{len(results)} sections passed. "
                f"Overall score: {avg_score}/100. "
                f"{non_compliant_count} section(s) require attention."
            )
