

class SameParentConstraint:
    def __init__(self, compile_template, parent_by_endpoint):
        self.compile_template = compile_template
        self.parent_by_endpoint = parent_by_endpoint
        self.rejected = set()

    def __call__(self, template, catalog):
        query, endpoints = self.compile_template(template, catalog)
        # Enforce equality for every physical SERVICE in this candidate, including
        # alternatives inside UNION. Different candidates may use different parents.
        if len({self.parent_by_endpoint[url] for url in endpoints}) != 1:
            self.rejected.add(query)
            raise ValueError('Candidate spans multiple registered parents')
        return query, endpoints
