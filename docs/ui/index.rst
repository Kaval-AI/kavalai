Using the Backoffice UI
=======================

The **backoffice** is Kaval.AI's management and monitoring interface — a FastAPI
service (:mod:`kavalai.backoffice`) backed by PostgreSQL or SQLite, with an
Angular front end. While the SDK *runs* your agents, the backoffice is where they are
**configured, inspected and observed**: every session, run, node and model call
a workflow produces is recorded and browsable here. It is the visual side of
Kaval.AI's *observable* pillar.

The backoffice reads two databases, and never the same one twice. Its own
schema holds projects, users and memberships; each **project** it manages points
at an *agent* database, which is where the runtime writes. The separation is
deliberate: an agent database can be handed to the backoffice read-mostly, and
several environments — local, staging, production — can be inspected from one
interface without their runtime data ever meeting.

Every page sits in one frame: a top bar with the user menu (**Profile**,
**Sign out**), and a sidebar with the **project switcher** above the pages of
the active project — **Overview**, **Conversations**, **Feedback**,
**Model calls**, **Agents**, **RAG** and **Settings** — and, for administrators,
**Users**. The switcher names the active project and the database its runs are
read from; it is the one place the active project changes, and every page
follows it.

.. contents:: On this page
   :local:
   :depth: 1


Running the backoffice
----------------------

Three things must exist before the interface is usable: a database carrying
both schemas, a configured sign-in, and one user to sign in as. They are treated in that order below. PostgreSQL is the production choice;
SQLite serves a single machine, as described at the end of this section.

Setting up PostgreSQL
^^^^^^^^^^^^^^^^^^^^^

The repository's ``docker-compose.yml`` provides an instance with the
``pgvector`` extension already present, which the RAG tables require:

.. code-block:: bash

   docker compose up -d postgres_db

It exposes PostgreSQL on host port ``6543`` with the development credentials
``kavalai_dev`` / ``kavalai_dev`` and a database of the same name, storing its
data under ``local_data/pgdata``.

An existing PostgreSQL server (version 13 or later) serves equally well. Only a
database and a role permitted to create an extension are needed:

.. code-block:: sql

   CREATE DATABASE kavalai;

Then, connected to that database:

.. code-block:: sql

   CREATE EXTENSION IF NOT EXISTS vector;

The schemas themselves need not be created by hand. Each migration set issues
``CREATE SCHEMA IF NOT EXISTS`` for its target before it runs, and the agents
set creates the ``vector`` extension as its first revision:

.. code-block:: bash

   # The backoffice's own tables: projects, users, memberships, caches.
   python -m kavalai.migrate_db backoffice

   # The agent runtime tables the backoffice reads: sessions, runs, tasks,
   # model call statistics.
   python -m kavalai.migrate_db agents

Both are idempotent and both read their connection from the environment —
``KAVALAI_BO_DB_URI`` / ``KAVALAI_BO_DB_SCHEMA`` for the first,
``KAVALAI_DB_URI`` / ``KAVALAI_DB_SCHEMA`` for the second. The two schemas may
share one instance, as they do in the development stack, or live on entirely
separate servers. Every variable is listed in :doc:`../reference/config`, and
the production arrangement in :doc:`../deploy/index`.

The RAG tables — the ``rag_collections`` registry and one table per
collection — belong to neither migration set. A RAG service creates them on
first use, which is its default. A service constructed with
``provision=False`` issues no DDL, so that the runtime role can hold data
privileges only; the registry and the collections are then created beforehand
by a job running under a role with owner privileges, through
``ensure_registry()`` and ``create_collection()``. The backoffice creates
neither: its RAG explorer reads the collections that exist, and a project
without any shows none.

Using SQLite instead
^^^^^^^^^^^^^^^^^^^^

Both variables also accept a ``sqlite:///path`` URI, and the schema variables
are then ignored, since SQLite has no schemas. The same two commands create
the tables in the named files:

.. code-block:: bash

   KAVALAI_BO_DB_URI=sqlite:///local_data/backoffice.db \
       python -m kavalai.migrate_db backoffice
   KAVALAI_DB_URI=sqlite:///local_data/agents.db \
       python -m kavalai.migrate_db agents

An agent server started with the same ``KAVALAI_DB_URI`` writes its sessions,
runs and tasks into that file, and a project of type **SQLite** pointing at
the file shows them. This suits development, a demonstration or a laptop: the
agent server and the backoffice must share a filesystem, and SQLite on a
network mount is not safe for a writer, so PostgreSQL remains the choice for a
deployment with more than one host.

Configuring sign-in
^^^^^^^^^^^^^^^^^^^

A user signs in with an address and a password, with a Google account, or
with either. Password sign-in needs no configuration beyond the key that
signs the session cookie:

.. code-block:: bash

   # Signs the session cookie. Required: there is no development fallback.
   KAVALAI_BO_SESSION_SECRET_KEY=...

The session cookie is marked ``Secure``, so a browser sends it over HTTPS
only. A backoffice served over plain HTTP — the local one of this page — sets
``KAVALAI_BO_SESSION_COOKIE_SECURE=false``, as ``.env.example`` does;
otherwise the browser may refuse the cookie and the sign-in does not hold.

Google sign-in is optional. To offer it, create an OAuth client in the Google
Cloud console, register ``{backoffice}/auth/google/callback`` as its authorised
redirect URI, and set:

.. code-block:: bash

   KAVALAI_BO_GOOGLE_CLIENT_ID=...
   KAVALAI_BO_GOOGLE_CLIENT_SECRET=...

   # Where a completed Google sign-in is redirected to.
   KAVALAI_BO_FRONTEND_URL=http://localhost:8000

With neither Google variable set, the sign-in page shows the password form
alone and the Google routes answer ``404``. Setting one without the other
stops the start-up, since a half-configured client is a mistake rather than a
choice.

The backoffice stores no passwords. ``users.password_hash`` holds a salted
scrypt hash that records its own cost parameters, so the parameters can be
raised later without invalidating existing accounts. A user whose hash is
``NULL`` can sign in through Google only.

Starting the service
^^^^^^^^^^^^^^^^^^^^

The development stack builds the image, applies the backoffice migrations and
serves the interface — API and compiled front end together — at
``http://localhost:8000``:

.. code-block:: bash

   docker compose up postgres_db backoffice-migrations backoffice

To run it from a checkout instead, start the API and the Angular development
server separately. The API binds to ``KAVALAI_BO_HOST`` / ``KAVALAI_BO_PORT``,
and the front end proxies to it, so ``KAVALAI_BO_FRONTEND_URL`` must then name
the Angular port:

.. code-block:: bash

   python -m kavalai.backoffice.server      # API, port 12800 unless set
   cd frontend && npm start                 # UI on http://localhost:8400

Signing in
^^^^^^^^^^

The landing page shows a form for the address and the password, and beneath
it a **Sign in with Google** button when a Google client is configured. A
refused password sign-in answers ``401 Invalid email or password`` whether the
address is unknown, has no password or the password is wrong, so the page
does not reveal which addresses are registered.

Creating the first user
^^^^^^^^^^^^^^^^^^^^^^^

Sign-in authenticates an identity; it does not grant one. An address is
admitted only if it already appears in the ``users`` table — a Google account
with an unknown address is refused with ``403 User not registered in the
system`` and the attempt is logged. Nothing self-registers, which is why an
installation that has just been migrated cannot yet be entered by anyone.

The first user is therefore created from the command line, with the script
that ships in the package. Make it an administrator: only administrators may
create projects and further users.

.. code-block:: bash

   python -m kavalai.backoffice.users add you@example.com \
     --name "Your Name" --admin

The script prompts for the password twice and stores only its hash. The
password is never a command-line argument, which would leave it in the shell
history and the process list; ``--password-stdin`` reads it from standard
input instead, for use from a provisioning script. A password is at least
eight characters long. The script reads ``KAVALAI_BO_DB_URI`` and
``KAVALAI_BO_DB_SCHEMA`` as the server does, or takes ``--db-uri`` and
``--db-schema``; in a container it is run with ``docker exec`` in the
backoffice container.

Two further forms cover the remaining cases:

.. code-block:: bash

   # A user that signs in through Google only: no password is stored.
   python -m kavalai.backoffice.users add you@example.com --admin --no-password

   # Replace the password of an existing user.
   python -m kavalai.backoffice.users set-password you@example.com

For Google sign-in the address must match the Google account exactly;
``name`` and ``picture`` are overwritten from the Google profile on every such
sign-in, so their initial values matter little.

Once that account can sign in, further users are added from the **Users**
page or with the same script, and every project from the interface itself.


Projects
--------

Everything in the backoffice is scoped to a **project**. A project carries a
name, a description, the connection details of its agent database, its members,
and a cache in which derived artefacts such as trained PCA models are kept. The
**Database Type** selects how the connection is described: a PostgreSQL project
names host, port, user, password, database and schema; a SQLite project names
the database file, which the backoffice must be able to read from its own
filesystem. A PostgreSQL project may also name a **RAG Schema**, for a
deployment that keeps its RAG collections in a schema of their own beside the
runtime tables; left empty, the collections are looked for in the schema above.
A project's **Overview** shows what its agent database holds; its
**Settings** page edits it, one card per concern — General, Database (with
**Test connection**), Access, Members, **Model providers**, **Sentiment
analysis** and the **Danger zone**, where the project is deleted by typing its
name. Administrators create a project with
**New project** in the switcher.

The database password is write-only. Every member of a project receives its
settings, and the password would let a viewer connect to the agent database
around their role and around the read-only setting below, so no page or
endpoint that lists a project carries it. A form that leaves the password
empty keeps the stored one — but only while the database type, host, port,
user and database stay the same; changing any of them asks for the password
again, so whoever may edit the host cannot send the stored password to another
server. An administrator who needs the password, to build a connection string
of their own, asks for it with **Show password** beside the connection strings;
the request is logged. **Test connection** checks the settings as they are
typed, before they are saved.

**Read-only** is on for every project unless switched off. The backoffice only
reads an agent database, and the database it is pointed at may be production,
so the guarantee is placed where it cannot be argued with: every connection a
read-only project opens is set to refuse writes by the database itself —
``default_transaction_read_only`` on PostgreSQL, ``PRAGMA query_only`` on
SQLite — whatever the connecting role would otherwise be allowed to do, and
the RAG explorer's service never creates a registry or a collection. A
project can be switched to read-write, which changes nothing today, since no
page writes; the switch exists so that a future page that must write cannot
do so on a project nobody opened for it.

**Model providers** holds the keys and settings the backoffice uses for the
project's own model calls — the sentiment analysis below; an agent server
reads its keys from its own environment. The card lists only the providers
that are configured — those with a key stored for the project or present in
the backoffice's environment — one line each, stating where the key comes
from (**Stored in the backoffice**, or **From the environment** with the
variable named) and who changed it last. **Edit** opens a provider's form,
one at a time, and **Add a provider** beneath the list opens it for a
provider not yet configured. A stored key is
write-only, for the reason the database password is: every member receives
the list, and a key shown to a viewer could be spent outside the backoffice.
The key field is therefore always empty, and typing a key replaces the stored
one. **Remove**, confirmed by a second click, deletes the project's key and
settings of a provider, after which the backoffice's environment applies
again. Keys are encrypted with ``KAVALAI_BO_ENCRYPTION_KEY``; without it the
card says so and disables the key fields, while the settings that are not
secret, such as the Ollama host, can still be saved. An address a key is sent
to — a **Base URL**, the Ollama **Host** — is changed by administrators only,
since whoever sets it could direct a stored key to a server of their choosing
and read it there; for an owner the field is disabled with that reason
beneath it. Owners and administrators store keys and settings; viewers see
the status and the settings only.

**Sentiment analysis** sets how a model reads the project's finished
conversations: whether it runs, the **Model** as ``provider/model``, its
**Reasoning effort** (the provider's default unless one is chosen), the
**Idle minutes** before a conversation is analysed, how many conversations one
pass analyses, an optional **Daily limit**, **Instructions** added to the
judge's prompt, and the external-identifier prefix whose conversations are left
out, ``eval:`` by default. The analysis cannot be switched on without a model,
and a model the server does not accept is refused with its reason. Above the
fields the card states whether this backoffice process runs the worker —
``KAVALAI_BO_ANALYSIS_WORKER=false`` keeps a process from running it — whether
a pass is running, when the last pass ran and how many conversations it
analysed, the error of the last failed pass, and the conversations analysed
and the judge's input and output tokens of the last 30 days. Owners and
administrators save the settings; viewers see them read-only. What an
assessment holds and how the worker proceeds is described in
:doc:`Analysing conversations in the backoffice <../guides/feedback>`.

.. image:: projectinfopage.png
   :alt: Project overview with the project switcher in the sidebar, the agent
         database's counters, and its activity and tokens per day over the last
         seven days
   :width: 100%

The figures and charts of the **Overview** are read from the agent database
rather than from the backoffice's own: conversations, runs, messages and tasks,
the tokens of the last seven days per day, and the average model call and run.
They are the first indication that a project's connection is sound and that
the runtime is in fact writing to the schema the project names.

The **Satisfaction** figure is the share of thumbs-up votes among all votes
of the last 30 days, with the number of votes beneath it, and a dash when there
were none; it opens the **Feedback** page. The **Feedback per day** card beside
the charts stacks the up and down votes of the same seven days as the other
charts, and closes with the verdicts of the conversations started in the last
30 days: how many received a vote, of how many, and how many of those received
only up votes (positive), only down votes (negative) or both (mixed). The
negative count opens the conversations narrowed to those with a thumbs down.
Feedback is read separately from the other figures, so a database without the
feedback table still shows its activity, and the reverse. Conversations
recorded by evaluation runs are left out of every feedback figure: they grade
the agent, and are not what its users reported.

The **Conversation sentiment** card summarises the assessments of the
conversations started in the last 30 days: one bar divided by sentiment, the
count of each — the negative count opens the conversations narrowed to those
assessed as negative — the outcomes, the three most frequent issues, and how
the assessments compare with the votes: of the assessed conversations whose
votes all point one way, how many the model judged positive when the votes
were up, or negative when they were down. Without an assessment in the period
the card says so and points to the Settings page. It is read apart from the
other figures, like the feedback, so either can fail without hiding the
other. Beneath the charts,
the **Connection strings** card gives the agent database's URI in the forms an
agent server and a client library take, with the password masked.

The backoffice reads an agent database and does not migrate it: the database
belongs to the deployment that runs the agent server. It therefore compares
the revision recorded in the database with the newest one it ships, and when
they differ the **Overview** opens with a warning that names both and the
command to run — ``python -m kavalai.migrate_db agents`` for a database that
is behind, an upgrade of the backoffice for one that is ahead. **Test
connection** reports the same beneath its result, and a page whose query
fails for that reason shows the warning in place of a database error.

The selected project follows the user across pages, and is stored as
``active_project_id``. If the project is later deleted, or the membership
revoked, that value is re-resolved on the next page load rather than left to
answer ``403`` — a session that goes stale repairs itself without a re-login.


Agents
------

The **Agents** page lists the agents that have written to the active project's
database. Selecting one renders its workflow as a graph — the same renderer the
documentation uses, so the picture in the interface and the picture in
:doc:`../tutorials/workflow` are produced by one code path — alongside the
declared **Input schema** and **Output schema** and the agent's headline
counters.

.. image:: agentspage.png
   :alt: Agents page with three agents listed and Green Village support
         selected: its workflow graph from start through a rag_query and an llm
         node to end, and its sessions, runs, messages, tasks and tokens of the
         last 30 days beneath it
   :width: 100%

The graph is the workflow as the engine parsed it, not as it was written: node
names carry their type beneath them — ``rag_query``, ``llm``, ``start``,
``end`` — so a definition can be checked against what is actually being served.

The counters below it — sessions, runs, messages, tasks, and input and output
tokens over the last 30 days — and the seven-day charts describe one agent
rather than the whole project, which makes
this the quickest view for judging how heavily a single agent is used.


Conversations
-------------

A **conversation** is a session: the runs triggered within it, the messages
exchanged, and the errors raised. The list is filtered by agent, by date range,
by external identifier and by the text of its messages — the external
identifier is how evaluation runs are found, since
:doc:`../guides/evaluation` records each case under ``eval:{tag}:{case}``.

.. image:: conversationpage.png
   :alt: Conversations table filtered to the bakery assistant's eval:baseline
         sessions, each row showing its last activity, an EVAL badge, the
         shortened session identifier, the agent, the first and last message,
         and its run, message and error counts
   :width: 100%

Each row shows the session's identifier, which can be copied, its first and
last messages and its counts; selecting it opens the conversation. Because a
Kaval.AI workflow's boundaries are typed, those messages are structured data
rather than prose: in the illustration each of the bakery assistant's last
messages opens with the ``status`` the workflow decided — ``stored``,
``needs_details`` or ``not_an_order`` — ahead of the ``subject`` and ``body``
it wrote, so what the workflow decided is legible without reading what it
wrote.

The list is ordered by **last activity** — the time of a session's most recent
run — and that is the time each entry shows. A conversation resumed today
therefore stands above one begun today and left idle since. The date range,
by contrast, filters on the time a session was created.

The **Feedback** column counts the thumbs-up and thumbs-down votes a
conversation received, or the reports without a vote, and shows a dash for a
conversation nobody rated. **More filters** at the end of the toolbar shows a
panel of further conditions beneath it, one column per list, and hides it
again. Its **Feedback** group lists
**Thumbs up**, **Thumbs down**, **Any feedback**, **No feedback**, **With
comment** and **With screenshot**; a conversation is listed when it matches any
checked condition, and the list follows each change at once, as it follows the
agent and the dates. The button counts the conditions in force, and each is
shown as a chip beneath the toolbar whose cross removes it. The conditions are
kept in the address as ``?feedback=down`` or ``?feedback=up,none``, which is
how the Overview and the Feedback page link to a narrowed list; **Clear
filters** removes them with the rest.

The **Sentiment** column shows the sentiment the analysis recorded as a badge
whose title names the outcome, and a dash for a conversation not analysed.
The **Sentiment** group of **More filters** narrows the list by sentiment, by
outcome and by issue kind, and by **Analysed** — any, analysed or not
analysed. Within each list a conversation matches any checked value; the lists
and the Feedback group must all match. **Not analysed** and a sentiment,
outcome or issue exclude each other, since the latter select analysed
conversations, and choosing one clears the other. The conditions are kept in
the address as ``?sentiment=negative,mixed``, ``?outcome=unresolved``,
``?issue=wrong_answer`` and ``?analysed=false``. The assessments are stored in
the backoffice's database and the conversations in the agent database, so the
matching conversations are passed from one to the other, and a filter that
matches more than 10,000 analysed conversations is refused with a request to
narrow the dates.

The **Runs** column shows, beside the number of runs, how many of them were
served from the answer cache (:doc:`../guides/caching`), when any were. The
**Answer cache** group of **More filters** narrows the list to conversations
with such a run (**Served from cache**) or without one (**Never from
cache**), kept in the address as ``?cached=true`` or ``?cached=false``.


The task debugger
-----------------

Opening a conversation descends one further level, to every run it contains,
in the order they started. Each run shows its messages, a timeline of its
steps, and — open by default for a conversation of up to three runs, for the
latest run otherwise, since each run's model calls are a request of their
own — its steps in execution order and the model calls it made. Every step
can be opened on its own.

.. image:: taskdebugger_detailed_view.png
   :alt: A conversation's steps with the parse step opened: the prompt it sent,
         the customer's email as its input, and as its output the intent and
         the order it extracted, shown as expandable trees
   :width: 100%

The timeline places each step on the run's time axis and, under a step, the
tool calls and the model calls it made, in the order they started — so the
time an agent step spent waiting for the model is visible as bars rather than
as a gap between its tool calls. A model call records the run that made it
but not the step, so the timeline assigns it by time: to the step whose span
holds the call's midpoint and, of several, to the one whose span the call
fills most closely. Two agent steps that run in parallel branches can
therefore exchange a call. The model calls of a run are drawn once its list
of model calls has loaded, which in a conversation means once the run has
been opened.

A run whose answer came from the answer cache is marked **Served from
cache**, and names the run that computed the answer when that run was
recorded. No node of the workflow ran: its only step is ``cache``, whose
inputs hold the key, the scope, the entry's creation time and expiry and the
input of the run that stored it, and it made no model call. The page of such
a run opens with the same statement.

Feedback is shown where it belongs. A report on one answer sits in a
**Feedback** section of that run, beneath its messages; a report on the
conversation as a whole, or on a run the session no longer holds, sits in a
**Feedback** card above the runs. Each report appears as on the Feedback page
described below.

The **Assessment** card above the runs shows what the sentiment analysis
recorded about the conversation: the sentiment with its score from -1 to 1,
the outcome, the summary, and each issue with its kind and note, an issue that
names a run leading to that run's card; the model, its reasoning effort and
the time of the analysis close it. An issue that names a run is shown in that
run as well, beside its feedback. Owners and administrators may **Analyse** a
conversation that has no assessment, or **Analyse again** one that has,
whether or not the analysis is switched on; it is one model call, billed to
the project's key, and a refusal — no model configured, or a failed call — is
shown in the card.

Each task records its duration and its status, and exposes the value that
entered it and the value that left it. Opening a step shows, for a model step,
the prompt it sent, and its input and output side by side as expandable trees:
here the ``parse`` node's output is the order it extracted from a customer's
email — the intent it classified, a customer name, a delivery date and two
items with product, quantity and unit. The **Input**, **Output** and
**Context** buttons beneath each run show the same for the run as a whole.

A ``rag_query`` node records its retrieval in the same place. Its inputs name
the query, the collection, ``top_k``, ``source_ids`` and ``min_similarity``;
with ``store: content`` its output holds the joined passage text as
``content`` and, as ``hits``, the identifier, source identifier, similarity and
metadata of each passage, so a retrieval can be judged from the task without
running the query again.

The run's context also carries the per-run template values a caller passed,
as ``run_templates``, since a prompt cannot be explained without them. A
failed run is recorded too: its context holds ``status`` and ``error`` and,
unless the engine was created with ``record_context=False``, the ``data`` the
run had reached.

Beneath the tasks, **Model Calls** lists the model calls the run made, oldest
first — model, call type, input, output and total tokens, and duration — with
the run's token total and a link to the same calls on the Model calls page.
The embedding calls of the run's ``rag_query`` nodes are among them. The
section shows the hundred most recent calls, and is absent when the run made
none.

This is the intended way to answer "why did it do that": each node's own input
and output are stored, so a wrong answer can be traced to the step that first
went wrong rather than inferred from the final reply. The rows come from the
task-logger backend described in :doc:`../guides/observability`, and are
written only when a workflow is run with one configured.


Feedback
--------

The **Feedback** page lists what people reported about the agents' answers,
newest first: the votes, ratings, comments, corrections and screenshots that
reach the agent server's ``POST /feedback``, usually from the chat widget (see
:doc:`../guides/feedback`). Reports on conversations recorded by evaluation
runs are left out. The page opens on the last 30 days rather than the
conversations' seven, because feedback is given far less often than a
conversation is held.

Above the list, five figures describe the same agent and dates: the
**Thumbs up** and **Thumbs down** votes, the **Satisfaction** — the share of up
votes among all votes — the **Rated conversations**, with the share of the
conversations started in the range that they represent, and the **Average
rating** of the reports that carry stars. The share of rated conversations is
shown because satisfaction alone misleads: people vote rarely, and more
readily when something went wrong.

The toolbar narrows the page by **Agent**, **From** and **To**, which apply to
the figures and the list alike, and by **Vote**, **With comment**, **With
screenshot** and a **Text** search over the comments and corrections, which
narrow the list only. Each report shows its vote, its rating as stars, when it
was given, the agent, the ``source`` and ``author`` the client recorded, its
tags, the comment, the **Correction** — what the answer should have been — and
a thumbnail of each screenshot, which opens full size. **Open conversation**
leads to the conversation, and the line beside it names the run the report is
about, or the conversation as a whole.

Comments and corrections are markdown written by whoever could reach the chat,
and are displayed as a restricted subset of it: paragraphs and line breaks,
bold, italic, code, lists, and links to ``http``, ``https`` and ``mailto``
addresses, which open in a new tab. The text is never inserted as HTML, so
markup in a comment is shown as written, and a link to any other scheme stays
text. An image in a comment is shown as its alternative text and is not
loaded, since a remote image would tell its author who read the comment and
when. The screenshots themselves are served by the backoffice from the agent
database, to members of the project only.


Model calls
-----------

The **Model calls** page lists every LLM and embedding call the runtime made:
provider and model, status, duration, prompt and completion tokens — cached
prompt and reasoning tokens among them — and the request and response payloads.
Each row is a :class:`~kavalai.ModelCallStat`. There is no cost column, and
deliberately so: providers report tokens rather than money, and cached input is
priced differently enough that a derived total would be wrong rather than
merely stale.

Each call is attributed to the run that made it: a row carries the run's
``run_id`` and ``session_id``, the embedding calls of a workflow's
``rag_query`` nodes included, whose response payload records no vectors.
Neither identifier is a foreign key, so the token counts outlive the
conversation they belong to. Selecting a call opens it beside the list: its
figures, links to its conversation and to the run's tasks, and the request and
response — as messages, with **Show as text**, or as JSON. Its run identifier
narrows the page to that run's calls.

Above the list, **Search** matches the model name and the text of the request
and response, and **From** and **To** bound when a call was recorded; both are
kept in the address, so a narrowed view can be shared. The **Token usage** card
adds up every call the filters select, not only the page shown: the calls and
how many failed, input tokens with the cached share, output tokens with the
reasoning share, embedding tokens, the average call, the tokens per day and a
row per model. It reports tokens only, for the reason given above. The
same filters are the page's ``run_id`` and ``session_id`` query parameters,
which is how the **Model calls** button of a conversation and the task
debugger reach it; **Show all calls** removes them.


RAG explorer
------------

The **RAG** page is the interface's answer to a question the SDK can only
answer in a notebook: what is actually in this index, and does it retrieve what
one would expect? It reads the project's vector collections directly through
the project's RAG service — :class:`~kavalai.rag.PostgresRagService` or
:class:`~kavalai.rag.SqliteRagService`, which share one storage model (see
:doc:`../guides/data_model`) — so it needs no agent, no workflow and no running
server — only a project whose database holds an index.

.. image:: ragexplorerpage.png
   :alt: RAG page with its collection and entry counters, the query "lost in
         outer space" against the songs collection, and the ranked results with
         similarity, source identifier, content and metadata
   :width: 100%

Two counters head the page — the number of collections in the database and the
total number of indexed entries across them. Beneath them sits the query form,
whose controls correspond one for one to the arguments of
:meth:`~kavalai.rag.BaseRagService.query`; the last three are under **More
options**:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Control
     - Effect
   * - **Query text**
     - The text to embed and search with. Pressing *Enter* submits it, as
       does **Search**.
   * - **Collection**
     - Which collection to search, listed with its number of entries.
       Collections are the unit of separation within one schema, and each is
       a table of its own, so a query searches exactly one. The ``default``
       collection is selected when there is one, otherwise the first.
   * - **Top**
     - How many neighbours to return.
   * - **Source IDs**
     - Restricts the search to given source identifiers — the way to ask what a
       specific document contains rather than what the corpus does.
   * - **Normalizer YAML**
     - An optional normalisation specification applied to the query text before
       it is embedded. It exists so that a query can be normalised exactly as
       the corpus was at indexing time.
   * - **Keep only the best match per source**
     - Collapses the chunks of a single document to its best-scoring chunk, so
       that a long document cannot occupy every result slot.

The embedding model is shown beneath the form rather than chosen: it is the
``provider/model`` identifier the selected collection was indexed with, as
recorded in the collection registry, and the RAG service embeds every query
against an existing collection with that model, since a different model yields
a different vector space, and therefore meaningless neighbours.

Results are returned ranked by **similarity**, reported as
higher-is-better cosine similarity (``1 - distance``) on every backend, so the
figures are comparable across storage engines. Each row carries its source
identifier, the retrieved content and the metadata it was indexed with — the
same ``rag_metadata`` a
:class:`~kavalai.rag.RagServiceResult` exposes to a workflow. Reading a
retrieval failure off this table is usually immediate: either the intended
passage is absent from the index, or it is present and ranked below something
else.

Projecting the embedding space
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Similarity figures say how close a match is; they do not say what the
neighbourhood looks like. **Compute PCA** fits a two-dimensional projection of
the collection so that it can be seen.

.. image:: trainingpca.png
   :alt: Training PCA dialog with the log of a finished training: the
         embeddings downloaded, the model computed, the sample points generated
         and stored in the cache
   :width: 100%

Training streams its progress over Server-Sent Events and can be stopped from
the dialog. The embeddings are exported from the collection, an incremental PCA
is fitted over them in batches, and both the fitted model and a sample of 500
projected points are stored in the project's cache. The work is done once per
collection: subsequent queries reuse the stored model, and a page whose
collection has no model yet says so plainly rather than showing an empty plot.
A query is projected from an embedding computed with the collection's recorded
model, the space in which the PCA was fitted.

.. image:: ragpcaprojector.png
   :alt: Two-dimensional PCA projection beneath the results, with the query as a
         large maroon point, its matches in green and the cached sample of the
         collection in grey
   :width: 100%

The projection then accompanies every query against that collection. The
cached sample is drawn in grey as the shape of the corpus, the query in
maroon, and its nearest neighbours in green; hovering a point reveals what it
is. Two
components of a many-hundred-dimensional space are a lossy summary and should
be read as one — but they answer questions a ranked list cannot. Whether the
retrieved matches form a cluster or are scattered, whether the query falls
inside the corpus or at its edge, and whether a collection is one body of text
or several, are all visible at a glance. A query that lands far from every grey
point is a query the index was never built to answer, and the similarity
figures beneath it should be read in that light.


Users and access
----------------

The **Users** page is administrator-only. It is where accounts are created
after the first and where they are removed. Its table lists each user with
their picture or initials, name and address, an ``admin`` badge for an
administrator, and ``password`` or ``Google only`` according to whether a
password is stored. **Add user** and each row's **Edit** open the same form:
address, name, picture URL, the **Administrator** switch and a password. The
password is optional — an account created without one signs in through Google
only — and when editing an empty password field keeps the stored one. The
server hashes the password and refuses one shorter than eight characters;
such a refusal is shown in the form, which stays open. **Delete** asks for
confirmation first, and the user's project memberships go with the account. An
administrator cannot delete their own account — the control is disabled, with
the reason beneath the table — which prevents an installation from being
locked out of itself.

The **Profile** page, reached from the user menu at the top right, is open to
every user and concerns only their own account. Its **Details** card changes
the name and the picture URL, and shows the address and the access badges,
which only an administrator changes; the name in the top bar follows a save.
A Google sign-in replaces the name and the picture with those of the Google
account at every such sign-in, as noted under *Creating the first user*. The **Password** card asks for the current
password and the new one twice. A user who signs in through Google only has no
current password; the card then sets a first one, after which the user can
also sign in with their address. The endpoints behind the page are
``GET /user/me``, ``PATCH /user/me`` (``name`` and ``picture``; any other field
is refused) and ``POST /user/me/password`` (``current_password``,
``new_password``). A wrong or missing current password is refused with one
message, whichever it was.

A picture URL, here and on the **Users** page, must be an absolute
``https://`` URL on another host than the backoffice. Every member who sees
the user loads the picture, and a request to the backoffice's own host would
carry their session cookie — a picture there would act in each viewer's name.

Membership is granted per project, in one of two roles. A **viewer** may read
everything the project exposes; an **owner** may in addition edit the project,
manage its members and delete it. The last owner of a project can be neither
removed nor demoted, so a project cannot be orphaned. Every project-scoped
endpoint verifies membership on the server, so the interface hides only what
the API would refuse in any case.
