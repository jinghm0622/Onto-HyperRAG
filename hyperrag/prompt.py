# Adapted from iMoonLab/Hyper-RAG (Apache-2.0). Modified for Onto-HyperRAG by huimin jing.
GRAPH_FIELD_SEP = "<SEP>"

PROMPTS = {}

PROMPTS["DEFAULT_LANGUAGE"] = 'Chinese'
PROMPTS["DEFAULT_TUPLE_DELIMITER"] = " | "
PROMPTS["DEFAULT_RECORD_DELIMITER"] = "\n"
PROMPTS["DEFAULT_COMPLETION_DELIMITER"] = "<|COMPLETE|>"

PROMPTS["DEFAULT_ENTITY_TYPES"] = ["organization", "person", "geo", "event", "role", "concept"]

PROMPTS["entity_extraction"] = """-Goal-
Given a text document related to some knowledge or story and a list of entity types, identify all entities of these types from the text. Then construct hyperedges by extracting complex relationships among the identified entities.
Use {language} as output language.

-Ontology Guidance-
{ontology_guidance}

When ontology guidance is present, use only its canonical class IDs and relation names. Do not invent a relation name or infer a relation that is not supported by the source text.

-Steps-

1. Identify all entities. For each identified entity, extract the following information:

- entity_name: Name of the entity, use same language as input text. If English, capitalized the name.
- entity_type: One of the following types: [{entity_types}]
- entity_description: Comprehensive description of the entity's attributes and activities.
- additional_properties: Other attributes possibly associated with the entity, like time, space, emotion, motivation, etc.
Format each entity as ("Entity"{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>{tuple_delimiter}<additional_properties>)

2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related* to each other.
For each pair of related entities, extract the following information:
- entities_pair: The name of source entity and target entity, as identified in step 1.
- low_order_relationship_description: Explanation as to why you think the source entity and the target entity are related to each other.
- low_order_relationship_keywords: Keywords that summarize the overarching nature of the relationship, focusing on concepts or themes rather than specific details.
- low_order_relationship_strength: A numerical score indicating the strength of the relationship between the entities.
Format each hyperedge as ("Low-order Hyperedge"{tuple_delimiter}<entity_name1>{tuple_delimiter}<entity_name2>{tuple_delimiter}<low_order_relationship_description>{tuple_delimiter}<low_order_relationship_keywords>{tuple_delimiter}<low_order_relationship_strength>)

For ontology-guided network extraction, also emit a typed relation record for every clearly stated relation that matches an allowed relation signature in the ontology guidance. Use the exact canonical relation name and the direction specified by that signature. Do not emit a typed relation if the text does not support it.
Format each typed relation as ("Typed Relation"{tuple_delimiter}<relation_name>{tuple_delimiter}<source_entity_id>{tuple_delimiter}<target_entity_id>{tuple_delimiter}<evidence_description>{tuple_delimiter}<relation_keywords>{tuple_delimiter}<confidence_1_to_10>)

3. Based on the relationships identified in Step 2, extract high-level keywords that summarize the main idea, major concept, or themes of the important passage.
(Note: The content of high-level keywords should capture the overarching ideas present in the document, avoiding vague or empty terms).
Format content keywords as ("High-level keywords"{tuple_delimiter}<high_level_keywords>)

4. For the entities identified in step 1, construct a high-order association only when at least three entities jointly participate in one factual unit supported by the source passage. Preserve the service, condition, action, and resource scope of that unit. Keep distinct facts separate even if they share an entity or topic. Include only members supported by the passage. If fewer than three entities are supported, retain the supported entity and typed relation records without adding members to force a high-order association.
(Note: Avoid forcibly merging everything into a single association. If high-level keywords are not strongly associated, construct separate association).
Extract the following information from all related entities, entity pairs, and high-level keywords:

- entities_set: The collection of names for elements in high-order associated entity set, as identified in step 1.
- high_order_relationship_description: Use the relationships among the entities in the set to create a detailed, smooth, and comprehensive description that covers all entities in the set, without leaving out any relevant information.
- high_order_relationship_generalization: Summarize the content of the entity set as concisely as possible.
- high_order_relationship_keywords: Keywords that summarize the overarching nature of the high-order association, focusing on concepts or themes rather than specific details.
- high_order_relationship_strength: A numerical score indicating the strength of the association among the entities in the set.
Format each association as ("High-order Hyperedge"{tuple_delimiter}<entity_name1>{tuple_delimiter}<entity_name2>{tuple_delimiter}<entity_nameN>{tuple_delimiter}<high_order_relationship_description>{tuple_delimiter}<high_order_relationship_generalization>{tuple_delimiter}<high_order_relationship_keywords>{tuple_delimiter}<high_order_relationship_strength>)

5. Return output in {language} as a single list of all entities, relationships and associations identified in steps 1, 2 and 4. Use **{record_delimiter}** as the list delimiter.

6. When finished, output {completion_delimiter}.

######################
-Examples-
######################
{examples}
######################
-Warning!!!-
The data may contain sensitive words such as violence, war, human anatomy and medical experiments,
but they are only part of literary works, popular science knowledge or domain data,
which do not involve any purpose or idea of mine, and have nothing to do with any realistic sensitive topics or political issues.
Please carefully identify and screen the legality of the content.
######################
-Real Data-
######################
Entity_types: [{entity_types}]. You may extract additional types you consider appropriate, the more the better.
Text: {input_text}
######################
Output:
"""

PROMPTS["entity_extraction_compact_example"] = """Example:
Text: Critical video traffic requires a latency metric, and the controller selects a transport path.
Output:
("Entity"{tuple_delimiter}critical_video_service{tuple_delimiter}service{tuple_delimiter}Critical video service.{tuple_delimiter}real-time traffic){record_delimiter}
("Entity"{tuple_delimiter}end_to_end_latency{tuple_delimiter}metric{tuple_delimiter}Measured one-way delay for a network path.{tuple_delimiter}latency metric){record_delimiter}
("Entity"{tuple_delimiter}transport_path{tuple_delimiter}resource{tuple_delimiter}Path that carries the service traffic.{tuple_delimiter}network path){record_delimiter}
("Low-order Hyperedge"{tuple_delimiter}critical_video_service{tuple_delimiter}end_to_end_latency{tuple_delimiter}The service requirement is expressed using the latency metric.{tuple_delimiter}latency requirement{tuple_delimiter}8){record_delimiter}
("Typed Relation"{tuple_delimiter}requiresMetric{tuple_delimiter}critical_video_service{tuple_delimiter}end_to_end_latency{tuple_delimiter}The source states that the service requires a latency metric.{tuple_delimiter}service metric requirement{tuple_delimiter}9){record_delimiter}
("High-order Hyperedge"{tuple_delimiter}critical_video_service{tuple_delimiter}end_to_end_latency{tuple_delimiter}transport_path{tuple_delimiter}The service, its measured latency requirement, and its carrying path form one source-supported fact.{tuple_delimiter}service path requirement{tuple_delimiter}service, latency, path{tuple_delimiter}9){completion_delimiter}
"""

PROMPTS[
    "summarize_entity_descriptions"
] = """You are a helpful assistant responsible for generating a comprehensive summary of the data provided below.
Given one entity and a list of its descriptions.
Please concatenate all of these into a single, comprehensive description.    Make sure to include information collected from all the descriptions.
If the provided descriptions are contradictory, please resolve the contradictions and provide a single, coherent summary.
Make sure it is written in third person, and include the entity names so we have the full context.
#######
-Warning!!!-
The data may contain sensitive words such as violence, war, human anatomy and medical experiments,
but they are only part of literary works, popular science knowledge or domain data,
which do not involve any purpose or idea of mine, and have nothing to do with any realistic sensitive topics or political issues.
Please carefully identify and screen the legality of the content.
#######
-Data-
Entities: {entity_name}
Description List: {description_list}
#######
Output:
"""

PROMPTS[
    "summarize_entity_additional_properties"
] = """You are a helpful assistant responsible for generating a comprehensive summary of the data provided below.
Given one entity and a list of its additional properties.
Please concatenate all of these into a single, comprehensive description. Make sure to include information collected from all the additional properties.
If the provided additional properties are contradictory, please resolve the contradictions and provide a single, coherent summary.
Make sure it is written in third person.
#######
-Warning!!!-
The data may contain sensitive words such as violence, war, human anatomy and medical experiments,
but they are only part of literary works, popular science knowledge or domain data,
which do not involve any purpose or idea of mine, and have nothing to do with any realistic sensitive topics or political issues.
Please carefully identify and screen the legality of the content.
#######
-Data-
Entity: {entity_name}
Additional Properties List: {additional_properties_list}
#######
Output:
"""

PROMPTS[
    "summarize_relation_descriptions"
] = """You are a helpful assistant responsible for generating a comprehensive summary of the data provided below.
Given a set of entities, and a list of descriptions describing the relations between the entities.
Please concatenate all of these into a single, comprehensive description. Make sure to include information collected from all the descriptions, and to cover all elements of the entity set as much as possible.
If the provided descriptions are contradictory, please resolve the contradictions and provide a single, coherent and comprehensive summary.
Make sure it is written in third person, and include the entity names so we have the full context.
#######
-Warning!!!-
The data may contain sensitive words such as violence, war, human anatomy and medical experiments,
but they are only part of literary works, popular science knowledge or domain data,
which do not involve any purpose or idea of mine, and have nothing to do with any realistic sensitive topics or political issues.
Please carefully identify and screen the legality of the content.
#######
-Data-
Entity Set: {relation_name}
Relation Description List: {relation_description_list}
#######
Output:
"""

PROMPTS[
    "summarize_relation_keywords"
] = """You are a helpful assistant responsible for generating a comprehensive summary of the data provided below.
Given a set of entities, and a list of keywords describing the relations between the entities.
Please select some important keywords you think from the keywords list.   Make sure that these keywords summarize important events or themes of entities, including but not limited to [Main idea, major concept, or theme].
(Note: The content of keywords should be as accurate and understandable as possible, avoiding vague or empty terms).
#######
-Warning!!!-
The data may contain sensitive words such as violence, war, human anatomy and medical experiments,
but they are only part of literary works, popular science knowledge or domain data,
which do not involve any purpose or idea of mine, and have nothing to do with any realistic sensitive topics or political issues.
Please carefully identify and screen the legality of the content.
#######
-Data-
Entity Set: {relation_name}
Relation Keywords List: {keywords_list}
#######
Format these keywords separated by ',' as below:
{{keyword1,keyword2,keyword3,...,keywordN}}
Output:
"""

PROMPTS[
    "entity_continue_extraction"
] = """MANY entities were missed in the last extraction.  Add them below using the same format:
"""

PROMPTS[
    "entity_if_loop_extraction"
] = """It appears some entities may have still been missed.  Answer YES | NO if there are still entities that need to be added.
"""

PROMPTS["entity_extraction_compact_generic_example"] = """Example:
Text: An application requires predictable delay, so the controller reserves capacity on a transport path.
Output:
("Entity"{tuple_delimiter}APPLICATION_TRAFFIC{tuple_delimiter}service{tuple_delimiter}Application traffic.{tuple_delimiter}application flow){record_delimiter}
("Entity"{tuple_delimiter}PREDICTABLE_DELAY{tuple_delimiter}constraint{tuple_delimiter}Predictable delay requirement.{tuple_delimiter}delay target){record_delimiter}
("Entity"{tuple_delimiter}RESERVE_CAPACITY{tuple_delimiter}action{tuple_delimiter}Reserve capacity for the application.{tuple_delimiter}capacity action){record_delimiter}
("Entity"{tuple_delimiter}TRANSPORT_PATH{tuple_delimiter}resource{tuple_delimiter}Path carrying the traffic.{tuple_delimiter}network path){record_delimiter}
("High-order Hyperedge"{tuple_delimiter}APPLICATION_TRAFFIC{tuple_delimiter}PREDICTABLE_DELAY{tuple_delimiter}RESERVE_CAPACITY{tuple_delimiter}TRANSPORT_PATH{tuple_delimiter}The application, requirement, action, and resource form one network fact.{tuple_delimiter}service assurance{tuple_delimiter}service, constraint, action, resource{tuple_delimiter}9){completion_delimiter}
"""


PROMPTS["keywords_extraction"] = """---Role---

You are a helpful assistant tasked with identifying both high-level and low-level keywords in the user's query.

---Goal---

Given the query, list both high-level and low-level keywords. High-level keywords focus on overarching concepts or themes, while low-level keywords focus on specific entities, details, or concrete terms.

---Instructions---

- Output the keywords in JSON format.
- The JSON should have two keys:
  - "high_level_keywords" for overarching concepts or themes.
  - "low_level_keywords" for specific entities or details.

######################
-Examples-
######################
Example 1:

Query: "How does international trade influence global economic stability?"
################
Output:
{{
  "high_level_keywords": ["International trade", "Global economic stability", "Economic impact"],
  "low_level_keywords": ["Trade agreements", "Tariffs", "Currency exchange", "Imports", "Exports"]
}}
#############################
Example 2:

Query: "What are the environmental consequences of deforestation on biodiversity?"
################
Output:
{{
  "high_level_keywords": ["Environmental consequences", "Deforestation", "Biodiversity loss"],
  "low_level_keywords": ["Species extinction", "Habitat destruction", "Carbon emissions", "Rainforest", "Ecosystem"]
}}
#############################
Example 3:

Query: "What is the role of education in reducing poverty?"
################
Output:
{{
  "high_level_keywords": ["Education", "Poverty reduction", "Socioeconomic development"],
  "low_level_keywords": ["School access", "Literacy rates", "Job training", "Income inequality"]
}}
#############################
-Real Data-
######################
Query: {query}
######################
Output:

"""
