
package com.signconnect.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.signconnect.entity.ConversationParticipant;
import com.signconnect.entity.ConversationParticipantId;

public interface ConversationParticipantRepository
        extends JpaRepository<ConversationParticipant, ConversationParticipantId> {

    List<ConversationParticipant> findAllByUserId(Long userId);

    boolean existsByConversationIdAndUserId(
            Long conversationId,
            Long userId
    );

    long countByConversationId(Long conversationId);
}
