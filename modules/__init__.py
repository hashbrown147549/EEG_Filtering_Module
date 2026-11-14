"""Registry of teaching modules for the shared app.

Teammates: add one line for your module. The value is "package.module:function".
It is imported lazily, so a broken module never stops the others from loading.
"""

MODULES = {
    "Filtering": "modules.filtering.ui:render",
    # "Spatial filtering (CSP)": "modules.csp.ui:render",
}
