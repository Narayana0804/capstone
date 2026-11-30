# -*- coding: utf-8 -*-
"""Assembles all documentation parts into COMPLETE_TECHNICAL_DOCUMENTATION.md and verifies quality."""

import os
import sys

# Ensure scratch is on python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from doc_parts.part1_intro import get_part1
from doc_parts.part2_arch import get_part2
from doc_parts.part3_modules import get_part3
from doc_parts.part4_classes_funcs import get_part4
from doc_parts.part5_flows_apis import get_part5
from doc_parts.part6_aiml import get_part6
from doc_parts.part7_frontend_security import get_part7
from doc_parts.part8_audit_closing import get_part8

def main():
    print("Beginning assembly of COMPLETE_TECHNICAL_DOCUMENTATION.md...")
    
    parts = [
        get_part1(),
        get_part2(),
        get_part3(),
        get_part4(),
        get_part5(),
        get_part6(),
        get_part7(),
        get_part8()
    ]
    
    full_doc = "\n\n---\n\n".join(parts)
    output_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "COMPLETE_TECHNICAL_DOCUMENTATION.md")
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_doc)
        
    print(f"Successfully wrote documentation to: {output_path}")
    file_size_kb = os.path.getsize(output_path) / 1024
    lines_count = len(full_doc.splitlines())
    words_count = len(full_doc.split())
    print(f"File Size: {file_size_kb:.2f} KB | Lines: {lines_count:,} | Words: {words_count:,}")
    
    # Run Quality Control Checks
    print("\n--- RUNNING QUALITY CONTROL VERIFICATION ---")
    
    # 1. Check all 32 sections
    missing_sections = []
    for i in range(1, 33):
        heading = f"# SECTION {i}:"
        if heading not in full_doc:
            missing_sections.append(i)
            
    if missing_sections:
        print(f"[FAIL] Missing section headings: {missing_sections}")
    else:
        print(f"[PASS] All 32 required section headings present (# SECTION 1 to # SECTION 32).")
        
    # 2. Check Mermaid diagrams
    mermaid_count = full_doc.count("```mermaid")
    print(f"[{'PASS' if mermaid_count >= 8 else 'FAIL'}] Mermaid diagrams count: {mermaid_count} (Required: >= 8)")
    
    # 3. Check for forbidden placeholders
    placeholders = ["TODO", "FIXME", "TBD", "[INSERT", "PLACEHOLDER"]
    found_placeholders = [p for p in placeholders if p in full_doc]
    print(f"[{'PASS' if not found_placeholders else 'FAIL'}] Placeholder check: {found_placeholders if found_placeholders else 'None found (clean)'}")
    
    # 4. Check for tables and math
    table_count = full_doc.count("| :---")
    math_count = full_doc.count("$$")
    print(f"[INFO] Markdown tables count: {table_count} | KaTeX display math blocks: {math_count}")
    
    print("\nAssembly and Quality Control verification complete.")

if __name__ == "__main__":
    main()
