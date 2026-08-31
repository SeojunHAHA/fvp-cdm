import re


def extract_findings_from_report(input_string: str) -> str:
    sections = re.split(r"(^[A-Z ,_.&]+:\n|(?<=\n)[A-Z ,_.&]+:\n)", input_string)
    section_dict = {}
    for i in range(1, len(sections), 2):
        title = sections[i].strip()
        content = sections[i + 1] if i + 1 < len(sections) else ""
        section_dict[title] = content.strip()

    if "TECHNIQUE:" in section_dict:
        del section_dict["TECHNIQUE:"]
    if "DOSE:" in section_dict:
        del section_dict["DOSE:"]
    if "DLP:" in section_dict:
        del section_dict["DLP:"]

    if "FINDINGS:" in section_dict:
        findings_found = False
        filtered_sections = {}
        for title, content in section_dict.items():
            if title == "FINDINGS:":
                findings_found = True
            if findings_found:
                filtered_sections[title] = content
        section_dict = filtered_sections

    output_string = ""
    for title, content in section_dict.items():
        output_string += f"{title}\n{content}\n\n"
    return output_string.strip()
