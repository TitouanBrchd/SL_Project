ISSUE_CODE_TO_NAME = {
    1: "VideoNotOpen",
    2: "FrameNotOpen",
    3: "NoPoseLandmarks",
    4: "NoRightHandLandmarks",
    5: "NoLeftHandLandmarks",
    6: "NoFaceLandmarks",
}

ISSUE_NAME_TO_CODE = {name: code for code, name in ISSUE_CODE_TO_NAME.items()}

HAND_ISSUE_CODES = {
    ISSUE_NAME_TO_CODE["NoRightHandLandmarks"],
    ISSUE_NAME_TO_CODE["NoLeftHandLandmarks"],
}


def issue_code(issue_name: str) -> int:
    return ISSUE_NAME_TO_CODE[issue_name]


def normalize_issue(issue):
    if isinstance(issue, int):
        return issue

    if isinstance(issue, str):
        if issue.isdigit():
            return int(issue)
        return ISSUE_NAME_TO_CODE.get(issue)

    return None