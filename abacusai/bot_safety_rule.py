from .return_class import AbstractApiClass


class BotSafetyRule(AbstractApiClass):
    """
    One safety rule a personal agent's tool calls are checked against

    Args:
        client (ApiClient): An authenticated API Client instance
        ruleId (str): The rule.
        scope (str): ORG (everyone in the organization), GROUP (one user group) or USER (one person's own).
        userGroupId (str): The group of a GROUP rule.
        action (str): EMAIL, MESSAGE or TOOL (every call of one tool).
        target (str): ANYONE, OUTSIDE, an email address, or '@domain'; for TOOL, a tool of the catalog or 'MCP:<server name>'.
        targetLabel (str): For TOOL, the tool by the name people know it by.
        decision (str): PAUSE (the task stops and asks) or NEVER (the call is refused).
        mine (bool): Whether it is the caller's own rule; any other is enforced by the organization.
        createdAt (int): When it was added (epoch seconds).
    """

    def __init__(
        self,
        client,
        ruleId=None,
        scope=None,
        userGroupId=None,
        action=None,
        target=None,
        targetLabel=None,
        decision=None,
        mine=None,
        createdAt=None,
    ):
        super().__init__(client, None)
        self.rule_id = ruleId
        self.scope = scope
        self.user_group_id = userGroupId
        self.action = action
        self.target = target
        self.target_label = targetLabel
        self.decision = decision
        self.mine = mine
        self.created_at = createdAt
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'rule_id': repr(self.rule_id),
            f'scope': repr(self.scope),
            f'user_group_id': repr(self.user_group_id),
            f'action': repr(self.action),
            f'target': repr(self.target),
            f'target_label': repr(self.target_label),
            f'decision': repr(self.decision),
            f'mine': repr(self.mine),
            f'created_at': repr(self.created_at),
        }
        class_name = "BotSafetyRule"
        repr_str = ',\n  '.join(
            [
                f'{key}={value}'
                for key, value in repr_dict.items()
                if getattr(self, key, None) is not None and key not in self.deprecated_keys
            ]
        )
        return f"{class_name}({repr_str})"

    def to_dict(self):
        """
        Get a dict representation of the parameters in this class

        Returns:
            dict: The dict value representation of the class parameters
        """
        resp = {
            'rule_id': self.rule_id,
            'scope': self.scope,
            'user_group_id': self.user_group_id,
            'action': self.action,
            'target': self.target,
            'target_label': self.target_label,
            'decision': self.decision,
            'mine': self.mine,
            'created_at': self.created_at,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
