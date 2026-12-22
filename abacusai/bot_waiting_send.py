from .return_class import AbstractApiClass


class BotWaitingSend(AbstractApiClass):
    """
    A message or a use of a tool one of the caller's personal agents holds until they approve it (the action gate), as its chat's card shows it

    Args:
        client (ApiClient): An authenticated API Client instance
        botId (str): The agent.
        name (str): The agent's name.
        deploymentConversationId (str): The caller's chat with that agent, where the card is.
        sendId (str): This one held card; a decision names it, so it acts on the card that was shown and never on a later one.
        createdAt (int): When the agent asked (epoch seconds).
        service (str): The service it goes out through (Gmail, Slack, Outlook, Teams), or the tool a held use of a tool uses.
        recipients (list): Who receives it, as the card names them; empty for a use of a tool.
        subject (str): Its subject, when it has one; for a use of a tool, what the call does.
        text (str): What it says; for a use of a tool, the fields the call sets, one per line.
        textCut (bool): Whether `text` is cut short; the chat's card has all of it.
        files (list): The names of the files that go with it.
        kind (str): send (a message to other people) or tool (a use of a tool a rule pauses).
    """

    def __init__(
        self,
        client,
        botId=None,
        name=None,
        deploymentConversationId=None,
        sendId=None,
        createdAt=None,
        service=None,
        recipients=None,
        subject=None,
        text=None,
        textCut=None,
        files=None,
        kind=None,
    ):
        super().__init__(client, None)
        self.bot_id = botId
        self.name = name
        self.deployment_conversation_id = deploymentConversationId
        self.send_id = sendId
        self.created_at = createdAt
        self.service = service
        self.recipients = recipients
        self.subject = subject
        self.text = text
        self.text_cut = textCut
        self.files = files
        self.kind = kind
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'bot_id': repr(self.bot_id),
            f'name': repr(self.name),
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'send_id': repr(self.send_id),
            f'created_at': repr(self.created_at),
            f'service': repr(self.service),
            f'recipients': repr(self.recipients),
            f'subject': repr(self.subject),
            f'text': repr(self.text),
            f'text_cut': repr(self.text_cut),
            f'files': repr(self.files),
            f'kind': repr(self.kind),
        }
        class_name = "BotWaitingSend"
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
            'bot_id': self.bot_id,
            'name': self.name,
            'deployment_conversation_id': self.deployment_conversation_id,
            'send_id': self.send_id,
            'created_at': self.created_at,
            'service': self.service,
            'recipients': self.recipients,
            'subject': self.subject,
            'text': self.text,
            'text_cut': self.text_cut,
            'files': self.files,
            'kind': self.kind,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
