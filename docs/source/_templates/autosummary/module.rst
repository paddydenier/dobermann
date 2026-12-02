{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}

{% if classes %}
.. rubric:: Classes

{#- A class that `dobermann` exports too is documented on its `dobermann`
    page; other namespaces link to that page instead of repeating it. #}
{%- set reexported = [] %}
{%- if fullname != "dobermann" %}
{%- set reexported = classes | select("in", top_level_api) | list %}
{%- endif %}
{%- if reexported %}

.. autosummary::
   :nosignatures:
{% for item in reexported %}
   ~dobermann.{{ item }}
{%- endfor %}
{%- endif %}

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in classes if item not in reexported %}
   {{ item }}
{%- endfor %}
{% endif %}

{% if functions %}
.. rubric:: Functions

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in functions %}
   {{ item }}
{%- endfor %}
{% endif %}
