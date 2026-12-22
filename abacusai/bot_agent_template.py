from .return_class import AbstractApiClass


class BotAgentTemplate(AbstractApiClass):
    """
    An agent's setup saved as a template, which the people it is shared with create an agent of their own from

    Args:
        client (ApiClient): An authenticated API Client instance
        templateId (str): The id of the template.
        name (str): The template's name.
        kind (str): project (saved from a project agent, for new project agents) or personal (saved from a personal agent, for new personal agents).
        agentName (str): The default name of an agent created from it: the name of the agent it was saved from.
        description (str): The description of an agent created from it.
        personality (str): The persona of an agent created from it.
        instructions (str): The instructions of an agent created from it.
        avatar (str): The avatar of an agent created from it.
        schedule (dict): The check-in schedule of an agent created from it (frequency, time, day_of_week); none keeps the default.
        routines (list): The routines an agent created from it gets ([{name, prompt, schedule, required_service_type or required_service, routine_id}]).
        isMine (bool): Whether the caller saved the template.
        canEdit (bool): Whether the caller may share or delete it (its creator or an org admin).
        accessConfig (dict): Who it is shared with ({org, user_ids, user_group_ids}); only for those who may change it.
        creatorName (str): Who saved it, on a personal template another member shared with the caller.
        createdAt (str): When it was saved.
    """

    def __init__(
        self,
        client,
        templateId=None,
        name=None,
        kind=None,
        agentName=None,
        description=None,
        personality=None,
        instructions=None,
        avatar=None,
        schedule=None,
        routines=None,
        isMine=None,
        canEdit=None,
        accessConfig=None,
        creatorName=None,
        createdAt=None,
    ):
        super().__init__(client, None)
        self.template_id = templateId
        self.name = name
        self.kind = kind
        self.agent_name = agentName
        self.description = description
        self.personality = personality
        self.instructions = instructions
        self.avatar = avatar
        self.schedule = schedule
        self.routines = routines
        self.is_mine = isMine
        self.can_edit = canEdit
        self.access_config = accessConfig
        self.creator_name = creatorName
        self.created_at = createdAt
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'template_id': repr(self.template_id),
            f'name': repr(self.name),
            f'kind': repr(self.kind),
            f'agent_name': repr(self.agent_name),
            f'description': repr(self.description),
            f'personality': repr(self.personality),
            f'instructions': repr(self.instructions),
            f'avatar': repr(self.avatar),
            f'schedule': repr(self.schedule),
            f'routines': repr(self.routines),
            f'is_mine': repr(self.is_mine),
            f'can_edit': repr(self.can_edit),
            f'access_config': repr(self.access_config),
            f'creator_name': repr(self.creator_name),
            f'created_at': repr(self.created_at),
        }
        class_name = "BotAgentTemplate"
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
            'template_id': self.template_id,
            'name': self.name,
            'kind': self.kind,
            'agent_name': self.agent_name,
            'description': self.description,
            'personality': self.personality,
            'instructions': self.instructions,
            'avatar': self.avatar,
            'schedule': self.schedule,
            'routines': self.routines,
            'is_mine': self.is_mine,
            'can_edit': self.can_edit,
            'access_config': self.access_config,
            'creator_name': self.creator_name,
            'created_at': self.created_at,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
