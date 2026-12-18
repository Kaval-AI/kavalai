Answer cache API
================

:mod:`kavalai.answer_cache` holds what a store of cached answers implements
(:class:`~kavalai.answer_cache.BaseAnswerCache`), the two stores the library
provides and the entry they keep. ``BaseAnswerCache``, ``CachedAnswer``,
``MemoryAnswerCache`` and ``GLOBAL_SCOPE`` are re-exported from ``kavalai``.
The run arguments that use a store are those of
:meth:`~kavalai.workflow.engine.WorkflowEngine.run`.

For the behaviour and its limits, read :doc:`../guides/caching`.

.. automodule:: kavalai.answer_cache
