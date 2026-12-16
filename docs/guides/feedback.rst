========
Feedback
========

A recorded run states what the agent was asked and what it answered. It does
not state whether the answer helped. **Feedback** is the second half of that
record: what the person who received the answer reported about it — a thumb
up or down, one to five stars, a comment, and, in an internal testing tool, a
screenshot. This guide describes where feedback is recorded, how a chat
application sends it, and how it is read.

Where feedback is recorded
--------------------------

Feedback is written to the agent database, beside the session and run it is
about, by the agent server that produced the answer. It is not sent to the
backoffice. The backoffice opens a project's database read-only — the
database itself refuses its writes — so the only component already writing
conversations is the one that records what people say about them. The
backoffice reads feedback as it reads every other table.

Two consequences follow. Feedback shares the conversation's lifetime: the rows
go with their session, run or agent through the foreign keys, so a purge that
deletes a conversation also deletes the comments and screenshots about it. And
a chat application needs no second endpoint or credential: it reports feedback
to the server it already talks to, behind the same authentication.

The tables are described in :doc:`data_model`.

Sending feedback over HTTP
--------------------------

An agent server whose engine records into an agent database serves
``POST /feedback`` beside ``/run_agent`` and ``/stream_agent``. The answer to
be rated is named by its run id, which ``/run_agent`` returns and the
``workflow_started`` event of ``/stream_agent`` carries:

.. code-block:: json

   {
     "session_id": "63868111-3dc4-40d8-8a25-f20f3f54cee4",
     "run_id": "961e7592-d3b5-41bb-a8a4-d3e0a6ba513a",
     "data": {
       "agent_response": "We open at 9."
     }
   }

A report names the run and carries any of the fields of
:class:`~kavalai.feedback.FeedbackIn`:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Meaning
   * - ``run_id``
     - The answer being rated. ``session_id`` instead rates the conversation
       as a whole; a run implies its session.
   * - ``vote``
     - ``up`` or ``down``.
   * - ``rating``
     - One to five stars.
   * - ``comment``
     - What the person wrote, in markdown, up to 20,000 characters.
   * - ``correction``
     - What the answer should have been.
   * - ``tags``
     - The application's own categories, such as ``wrong-price``.
   * - ``client_key``
     - The sender's key for this report; see below.
   * - ``source``, ``author``, ``metadata``
     - The application that sent the report, its own opaque identifier for
       the person, and anything else it wants kept with the report.
   * - ``attachments``
     - Images as ``data:`` URLs; see `Attachments`_.

A report must carry at least a vote, a rating, a comment, a correction, a tag
or an attachment. The server answers with the id of the recorded feedback:

.. code-block:: text

   POST /feedback {"run_id": "961e7592-…", "client_key": "answer-1",
                   "vote": "down"}
   200 {"feedback_id": "0cc2c76d-4917-4a59-9f91-730f44957a97"}

A run that does not exist, or that belongs to another agent recorded in the
same database, answers 404 with ``no such run``. The two cases are
indistinguishable on purpose: the endpoint does not reveal whether a run id
exists elsewhere.

One report, sent in parts
-------------------------

A person usually votes first and writes a comment afterwards, or changes their
mind about the vote. Counting each message as separate feedback would count
one opinion twice. A report sent again under the same ``client_key`` within the
session therefore updates the row it created: the fields it carries replace
the stored ones, the fields it omits keep theirs, and its attachments are
added.

.. code-block:: text

   POST /feedback {"run_id": "961e7592-…", "client_key": "answer-1",
                   "comment": "We open at 8 on Saturdays."}
   200 {"feedback_id": "0cc2c76d-4917-4a59-9f91-730f44957a97"}

The same feedback id is returned, and the row now holds the vote ``down`` and
the comment. Reports sent without a key are never merged.

Attachments
-----------

An attachment is an image sent as a base64 ``data:`` URL. The accepted types
are PNG, JPEG, WebP and GIF; SVG is refused, because an SVG document can carry
script and the backoffice displays attachments to every member of the project.
The declared type must match the first bytes of the image, since the
backoffice serves the file under the recorded type. A report holds at most
five attachments of at most 2 MB each, counted over every part sent under one
key.

Attachments are refused unless the server is configured to accept them:

.. code-block:: text

   422 {"detail": "attachments are not accepted here"}

On a public website, anyone who reaches the chat could otherwise store images
in the operator's database. An internal testing tool enables them with
``KAVALAI_AGENT_FEEDBACK_ATTACHMENTS=true`` under ``python -m kavalai.server``,
or with :class:`~kavalai.feedback.FeedbackSettings` when the router is mounted
in an application of its own:

.. code-block:: python

   from kavalai.feedback import FeedbackSettings
   from kavalai.server import create_agent_router

   router = create_agent_router(
       engine, session_maker, feedback=FeedbackSettings(attachments=True)
   )

``FeedbackSettings(enabled=False)`` leaves the route out. A host that serves
feedback from a route of its own, with its own admission checks, calls
:func:`kavalai.server.record_feedback`, which answers in the same HTTP terms.

Sending feedback from the chat widget
-------------------------------------

The chat widget renders thumbs under each answer when it is given an
``onFeedback`` callback, and its connector's ``sendFeedback`` is such a
callback. It posts to the server's ``/feedback``, with the connector's own
headers, and sends every report about one answer under one ``client_key``:

.. code-block:: javascript

   const connector = KavalChatbot.agentConnector({ url: "/stream_agent" });
   KavalChatbot.mount({
     connector: connector,
     feedbackComment: true,
     onFeedback: connector.sendFeedback,
   });

See :doc:`../reference/widget` for the options.

Sending feedback from Python
----------------------------

:class:`~kavalai.client.AgentClient` remembers the run id of the last answer
:meth:`~kavalai.client.AgentClient.run_agent` returned, so rating it needs no
id:

.. code-block:: python

   reply = await client.run_agent(client.input_schema(user_message="Hi"))
   await client.send_feedback(vote="up", client_key="answer-1")

Within a process that holds the :class:`~kavalai.agent_service.AgentService`
— a browser tab under Pyodide, for instance — feedback is recorded directly
with :meth:`~kavalai.agent_service.AgentService.add_feedback`.

Analysing conversations in the backoffice
-----------------------------------------

Most conversations receive no vote. To describe the others, the backoffice
can have a model read each finished conversation — its transcript and the
feedback reported about it — and record an **assessment**: the user's
sentiment (``positive``, ``neutral``, ``negative`` or ``mixed``, with a score
from -1 to 1), the outcome (``resolved``, ``partially_resolved``,
``unresolved``, ``abandoned`` or ``unclear``), the issues it found — each a
kind (``wrong_answer``, ``incomplete``, ``misunderstood``, ``refused``,
``tone``, ``error``, ``frustration`` or ``other``), the run of the turn it
concerns and a note — and a short summary. Feedback in the transcript
outweighs what the model infers.

The analysis runs in the backoffice rather than in the agent server, for
three reasons: it takes no resources from the production service, its model
calls are billed to the account the project chooses, and its settings change
without a redeployment. The agent database is only read; assessments are
stored in the backoffice's database (``session_assessments``), keyed by the
session they describe.

It is off until a project's owner switches it on, under **Sentiment
analysis** on the **Settings** page, which names the model as
``provider/model``, its reasoning effort, how long a conversation must be
idle before it is analysed (30 minutes by default), how many conversations
one pass analyses and, optionally, a daily limit and instructions added to
the judge's prompt. Sessions of evaluation runs (``eval:``) are left out by
default. The key comes from the project's stored keys under **Model
providers**, or else from the backoffice's environment — see
:doc:`../deploy/index`.

A worker in the backoffice process looks for due conversations once a
minute, latest activity first, within the last 30 days. A conversation
active since its assessment is analysed again. Each pass first takes the
project's lease in ``analysis_state``, so several backoffice replicas never
analyse one project at once, and stops at the first failed model call — a
wrong key fails every conversation alike — recording the error, which the
Settings page shows. ``KAVALAI_BO_ANALYSIS_WORKER=false`` keeps a process
from running the worker. Assessments of sessions deleted from the agent
database are removed by the next pass.

``GET /agents/sessions/{project}`` filters by ``sentiment``, ``outcome`` and
``issue`` (each repeatable) and by ``analysed``, and every row carries its
``assessment``. Since the assessments and the sessions are in two databases,
the matching session ids are passed to the agent database's query; a filter
matching more than 10,000 analysed conversations is refused with a request to
narrow the dates. ``POST /projects/{project}/analysis/sessions/{session}``
analyses one conversation at once, and
``GET /projects/{project}/analysis/summary`` counts the assessments of a
range and compares them with the votes of the same conversations.
