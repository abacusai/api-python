from .return_class import AbstractApiClass


class AudioListenerGlossary(AbstractApiClass):
    """
    The organization's Listener glossary: its own names and terms, which its sessions' transcripts and summaries spell as listed.

    Args:
        client (ApiClient): An authenticated API Client instance
        terms (list): The organization's terms, oldest first.
        autoAdd (bool): Whether this user's sessions may add terms to the glossary when they end.
        maxTerms (int): The most terms the glossary holds.
        maxTermChars (int): The most characters a term may have.
    """

    def __init__(self, client, terms=None, autoAdd=None, maxTerms=None, maxTermChars=None):
        super().__init__(client, None)
        self.terms = terms
        self.auto_add = autoAdd
        self.max_terms = maxTerms
        self.max_term_chars = maxTermChars
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'terms': repr(self.terms),
            f'auto_add': repr(self.auto_add),
            f'max_terms': repr(self.max_terms),
            f'max_term_chars': repr(self.max_term_chars),
        }
        class_name = "AudioListenerGlossary"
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
            'terms': self.terms,
            'auto_add': self.auto_add,
            'max_terms': self.max_terms,
            'max_term_chars': self.max_term_chars,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
